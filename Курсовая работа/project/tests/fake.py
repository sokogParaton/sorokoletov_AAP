"""Заглушка вместо модели: случайные вероятности, которые зависят только от префикса."""
import random

import torch

VOCAB = 40


def encode(text):
    """Каждый символ считается отдельным токеном."""
    return [ALPHABET.index(ch) for ch in text]


ALPHABET = ' \n,абвгдежзийклмнопрстуфхцчшщыьэюя()123'


class FakeContext:
    def __init__(self, seed):
        self.seed, self.prefix = seed, ()
        self.last = self.row(())

    def row(self, prefix):
        rnd = random.Random(f'{self.seed}{prefix}')
        return torch.log_softmax(torch.tensor([rnd.gauss(0, 2) for _ in range(VOCAB)]), dim=-1)

    def extend(self, tokens):
        self.prefix += tuple(tokens)
        self.last = self.row(self.prefix)
        return self.last

    def peek(self, tokens):
        return torch.stack([self.row(self.prefix + tuple(tokens[:i + 1])) for i in range(len(tokens))])

    def peek_batch(self, variants):
        return torch.stack([self.peek(v) for v in variants])
