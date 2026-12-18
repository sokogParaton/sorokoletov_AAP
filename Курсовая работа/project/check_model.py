"""Сверка поиска по дереву с полным перебором и с библиотекой transformers.

Считается в float32: так меньше расхождений из-за округления.
"""
import argparse
import json

import torch

from cards import load_crops
from constraints import Choice
from evaluate import now
from lm import DEVICE, MAX_CHARS, LanguageModel
from search import beam, best_first, exhaustive, greedy


def by_library(lm, prompt, tree):
    """Жадная генерация средствами transformers, разрешенные токены дает наше дерево."""
    def allowed(_, ids):
        state = tree.start
        for token in ids[len(prompt):].tolist():
            if token == lm.eos:             # библиотека спрашивает еще раз уже после конца ответа
                return [lm.eos]
            state = tree.step(state, token)
        return [lm.eos] if tree.finished(state) else [int(t) for t in tree.allowed(state)]

    ids = torch.tensor([prompt], device=DEVICE)
    out = lm.model.generate(ids, attention_mask=torch.ones_like(ids), prefix_allowed_tokens_fn=allowed,
                            do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                            max_new_tokens=30, eos_token_id=lm.eos, pad_token_id=lm.eos)
    return [t for t in out[0, len(prompt):].tolist() if t != lm.eos]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='model/best')
    ap.add_argument('--data', default='data/test.jsonl')
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--batch', type=int, default=64, help='сколько строк справочника считать за одно обращение')
    ap.add_argument('--full-text', action='store_true', help='читать описание целиком, а не первые 1500 символов')
    ap.add_argument('--out', default='results/check.jsonl')
    args = ap.parse_args()

    lm = LanguageModel(args.model, dtype=torch.float32, max_chars=None if args.full_text else MAX_CHARS)
    crops = load_crops()
    tree = Choice(crops, lm.encode)
    sequences = [lm.encode(f' {c}\n') for c in crops]
    with open(args.data, encoding='utf-8') as f:
        items = [json.loads(line) for line in f][:args.limit]
    head = lm.encode('Культура:')
    with open(args.out, 'w', encoding='utf-8') as f:
        for n, item in enumerate(items, 1):
            prompt = lm.prompt(item['description']) + head
            context = lm.read(prompt)
            start, row = context.mark(), {'code': item['code'], 'crop': item['crop']}

            calls, t = lm.calls, now()
            values = exhaustive(context, sequences, args.batch)
            row['full'] = {'seconds': now() - t, 'calls': lm.calls - calls}
            order = sorted(range(len(crops)), key=lambda i: -values[i])[:3]
            row['full']['top'] = [[crops[i], values[i]] for i in order]

            context.back(start)
            calls, t = lm.calls, now()
            search = best_first(context, tree)
            top = [next(search)]
            row['best'] = {'seconds': now() - t, 'calls': lm.calls - calls}
            top += [next(search) for _ in range(2)]
            row['best']['top'] = [[crops[sequences.index(tokens)], score] for tokens, score in top]

            context.back(start)
            tokens, score = beam(context, tree, 4)
            row['beam'] = [crops[sequences.index(tokens)], score]

            context.back(start)
            tokens = greedy(context, tree)
            i = sequences.index(tokens)
            row['greedy'] = [crops[i], values[i]]
            row['library'] = by_library(lm, prompt, tree) == tokens
            row['mass'] = torch.tensor(values).exp().sum().item()      # вероятность, что ответ есть в справочнике
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            if n % 20 == 0:
                print(n, flush=True)


if __name__ == '__main__':
    main()
