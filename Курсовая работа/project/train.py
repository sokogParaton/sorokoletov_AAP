"""Дообучение языковой модели на карточках сортов.

Модель читает описание и продолжает его карточкой. Ошибка считается только
по токенам карточки: описание модель видит, но писать не учится.

У маленькой модели меняются все веса. Большая в видеопамять для этого не
помещается: ее веса сжаты до 4 бит и заморожены, а обучаются добавки LoRA
(ключ --lora задает их ранг).
"""
import argparse
import json
import math
import random
import time

import torch

from cards import make_card
from lm import BASE, DEVICE, MAX_CHARS, LanguageModel


def load(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def encode(lm, item):
    card = make_card(item['crop'], item['ripeness'], item['regions'])
    return lm.prompt(item['description']), lm.encode(card) + [lm.eos]


def batches(examples, size, rnd):
    """Пачки из примеров близкой длины, чтобы меньше считать пустых мест."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]) + rnd.random() * 40)
    packs = [order[i:i + size] for i in range(0, len(order), size)]
    rnd.shuffle(packs)
    return [[examples[i] for i in pack] for pack in packs]


def parts(pack, limit):
    """Делит пачку на части не больше limit токенов: столько помещается в видеопамять за один раз."""
    out = [[]]
    for example in sorted(pack, key=lambda e: len(e[0]) + len(e[1])):      # последний в части самый длинный
        if out[-1] and limit and (len(out[-1]) + 1) * (len(example[0]) + len(example[1])) > limit:
            out.append([])
        out[-1].append(example)
    return out


def collate(pack):
    longest = max(len(p) + len(c) for p, c in pack)
    ids, labels, mask = [], [], []
    for p, c in pack:
        pad = longest - len(p) - len(c)
        ids.append(p + c + [0] * pad)
        labels.append([-100] * len(p) + c + [-100] * pad)      # -100 значит «не учитывать»
        mask.append([1] * (len(p) + len(c)) + [0] * pad)
    return (torch.tensor(x, device=DEVICE) for x in (ids, labels, mask))


def loss_of(model, pack):
    """Средняя ошибка по токенам карточек и число этих токенов."""
    ids, labels, mask = collate(pack)
    places = (labels != -100).any(dim=0).nonzero()[:, 0]      # где стоят карточки, в других местах вероятности не нужны
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=places - 1).logits
    loss = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), labels[:, places].reshape(-1), ignore_index=-100)
    return loss, sum(len(c) for _, c in pack)


def free_memory():
    """Без этого кэш видеопамяти на Mac разрастается, и начинается подкачка с диска."""
    if DEVICE == 'mps':
        torch.mps.synchronize()
        torch.mps.empty_cache()


def add_lora(model, rank):
    """Замораживает веса и добавляет к каждому линейному слою две маленькие обучаемые матрицы."""
    from peft import LoraConfig, get_peft_model
    for p in model.parameters():
        p.requires_grad = False
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                                             target_modules='all-linear', task_type='CAUSAL_LM'))
    # промежуточные значения слоев не хранятся, а считаются заново: медленнее, но памяти нужно меньше
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model


def dev_loss(model, dev, batch, limit=0):
    """Средняя ошибка на один токен карточки."""
    model.eval()
    total, count = 0, 0
    with torch.no_grad():
        for i in range(0, len(dev), batch):
            for part in parts(dev[i:i + batch], limit):
                loss, n = loss_of(model, part)
                total, count = total + loss.item() * n, count + n
            free_memory()
    return total / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=BASE)
    ap.add_argument('--out', default='model')
    ap.add_argument('--train', default='data/train.jsonl')
    ap.add_argument('--dev', default='data/dev.jsonl')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--tokens', type=int, default=0, help='сколько токенов обрабатывать за раз, 0: пачку целиком')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--lora', type=int, default=0, help='ранг добавок LoRA, 0: обучать все веса')
    ap.add_argument('--full-text', action='store_true', help='не обрезать описания до 1500 символов')
    args = ap.parse_args()

    rnd = random.Random(2026)
    torch.manual_seed(2026)
    if DEVICE == 'cuda':            # при нехватке видеопамяти лучше остановиться, чем медленно считать в обычной
        torch.cuda.set_per_process_memory_fraction(0.8)
    lm = LanguageModel(args.model, dtype=None if args.lora else torch.float32,
                       max_chars=None if args.full_text else MAX_CHARS)
    model = add_lora(lm.model, args.lora) if args.lora else lm.model
    weights = [p for p in model.parameters() if p.requires_grad]
    size = sum(p.numel() for p in weights)
    print(f'обучаемых параметров {size:,}', flush=True)
    train = [encode(lm, x) for x in load(args.train)]
    dev = [encode(lm, x) for x in load(args.dev)]

    steps = args.epochs * math.ceil(len(train) / args.batch)
    optimizer = torch.optim.AdamW(weights, lr=args.lr, weight_decay=0.01)
    warmup = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))

    log, curve, recent, step, started = [], [], [], 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = []
        for pack in batches(train, args.batch, rnd):
            total, count = 0, sum(len(c) for _, c in pack)
            for part in parts(pack, args.tokens):
                loss, n = loss_of(model, part)
                (loss * n / count).backward()           # сумма по частям равна ошибке на всей пачке
                total += loss.item() * n / count
            if not math.isfinite(total):
                raise SystemExit(f'шаг {step}: ошибка перестала быть числом')
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            free_memory()
            epoch_loss.append(total)
            recent.append(total)
            step += 1
            if step % 25 == 0:
                curve.append({'step': step, 'loss': sum(recent) / len(recent), 'seconds': time.time() - started})
                recent = []
                print(f"шаг {step}/{steps}, ошибка {curve[-1]['loss']:.4f}, {curve[-1]['seconds']:.0f} с", flush=True)
        log.append({'epoch': epoch, 'train_loss': sum(epoch_loss) / len(epoch_loss),
                    'dev_loss': dev_loss(model, dev, args.batch, args.tokens), 'seconds': time.time() - started})
        print(log[-1], flush=True)
        model.save_pretrained(f'{args.out}/epoch{epoch}')
        lm.tokenizer.save_pretrained(f'{args.out}/epoch{epoch}')
        with open(f'{args.out}/log.json', 'w', encoding='utf-8') as f:
            json.dump({'args': vars(args), 'parameters': size, 'steps': steps, 'log': log, 'curve': curve}, f, indent=1)


if __name__ == '__main__':
    main()
