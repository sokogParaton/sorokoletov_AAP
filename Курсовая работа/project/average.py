"""Усредняет веса двух моделей, полученных на двух этапах обучения."""
import argparse
import json

import torch

from lm import LanguageModel
from train import dev_loss, encode, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('first')
    ap.add_argument('second')
    ap.add_argument('--out', default='model/best')
    args = ap.parse_args()

    result = LanguageModel(args.first, dtype=torch.float32)
    other = LanguageModel(args.second, dtype=torch.float32).model.state_dict()
    with torch.no_grad():
        for name, weight in result.model.state_dict().items():
            if weight.is_floating_point():
                weight.copy_((weight + other[name]) / 2)
    error = dev_loss(result.model, [encode(result, x) for x in load('data/dev.jsonl')], 8)
    print(f'ошибка на настроечной выборке {error:.4f}')
    with open('results/average.json', 'w', encoding='utf-8') as f:
        json.dump({'first': args.first, 'second': args.second, 'dev_loss': error}, f, indent=1)
    result.model.half().save_pretrained(args.out)       # половинная точность, файл вдвое меньше
    result.tokenizer.save_pretrained(args.out)


if __name__ == '__main__':
    main()
