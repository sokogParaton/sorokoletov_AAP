"""Языковая модель: подсказка, кэш внимания, вероятности следующего токена."""
import json
import os

os.environ.setdefault('USE_HUB_KERNELS', 'NO')     # не скачивать сторонние ускорители вместе с моделью

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
BASE = 'ai-forever/rugpt3small_based_on_gpt2'
BIG = 'RefalMachine/RuadaptQwen3-4B-Instruct'      # 4 млрд параметров, нужна видеокарта NVIDIA
MAX_CHARS = 1500          # при обучении и в основных опытах описания длиннее обрезались


def wait():
    """Ждет конца вычислений на видеокарте, иначе замеры времени неверны."""
    if DEVICE == 'mps':
        torch.mps.synchronize()
    elif DEVICE == 'cuda':
        torch.cuda.synchronize()


def load_model(name, dtype=None):
    """Загружает модель. Если в папке лежат только добавки LoRA, загружает и исходную модель.

    Большая модель хранится в 4 битах, dtype задает точность вычислений. Словарь
    и нормировки остаются в float32, чтобы вероятности меньше округлялись.
    """
    config = os.path.join(name, 'adapter_config.json')
    source = name
    if os.path.exists(config):
        with open(config, encoding='utf-8') as f:
            source = json.load(f)['base_model_name_or_path']
    if source == BIG:
        four_bit = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                                      bnb_4bit_compute_dtype=dtype or torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32, quantization_config=four_bit,
                                                     device_map={'': DEVICE})
    else:
        model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype or torch.float16).to(DEVICE)
    if source != name:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, name)
    return model.eval()


class LanguageModel:
    def __init__(self, name=BASE, dtype=None, max_chars=MAX_CHARS):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = load_model(name, dtype)
        self.eos = self.tokenizer.eos_token_id
        # токены, на которых заканчивается строка: конец текста и все, где есть перевод строки
        self.stop = {i for t, i in self.tokenizer.get_vocab().items() if 'Ċ' in t} | {self.eos}
        self.max_chars = max_chars        # None: описание читается целиком
        self.calls = 0

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, tokens):
        return self.tokenizer.decode(tokens)

    def prompt(self, description):
        return self.encode(f'Описание сорта: {description[:self.max_chars]}\n')

    def read(self, tokens):
        return Context(self, tokens)


class Context:
    """Прочитанный моделью текст. В last лежат логарифмы вероятностей следующего токена."""

    def __init__(self, lm, tokens):
        self.lm, self.cache, self.size = lm, None, 0
        self.last = self.extend(tokens)

    def _run(self, batch, keep):
        self.lm.calls += 1
        ids = torch.tensor(batch, device=DEVICE)
        with torch.inference_mode():
            out = self.lm.model(input_ids=ids, cache=self.cache, use_cache=True, logits_to_keep=keep)
            self.cache = out.cache
            return torch.log_softmax(out.logits.float(), dim=-1)

    def extend(self, tokens):
        """Дописывает токены в текст и возвращает распределение после последнего."""
        self.last = self._run([tokens], 1)[0, -1]
        self.size += len(tokens)
        return self.last

    def mark(self):
        return self.size, self.last

    def back(self, mark):
        """Возвращает текст к запомненному месту, чтобы не читать подсказку заново."""
        size, self.last = mark
        if self.size > size:
            self.cache.crop(size - self.size)
        self.size = size

    def peek(self, tokens):
        """Распределения после каждого из токенов. Сам текст не меняется."""
        rows = self._run([tokens], len(tokens))[0]
        self.cache.crop(-len(tokens))
        return rows

    def peek_batch(self, variants):
        """То же для нескольких продолжений одинаковой длины."""
        self.cache.batch_repeat_interleave(len(variants))
        rows = self._run(variants, len(variants[0]))
        self.cache.batch_select_indices(torch.tensor([0], device=DEVICE))
        self.cache.crop(-len(variants[0]))
        return rows
