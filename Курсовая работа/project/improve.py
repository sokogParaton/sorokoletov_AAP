"""Проверка двух улучшений: описание целиком и поправка на частоту культуры.

Модель обучалась на выборке, где частых культур искусственно мало. Поправка
возвращает эту информацию: к логарифму вероятности строки прибавляется
вес * log(числа сортов культуры в реестре до 2021 года). Вес подбирается
на настроечной выборке, итог считается на второй проверочной.
"""
import argparse
import csv
import json
import math
from collections import Counter
from itertools import islice

from baseline import load
from cards import load_crops
from constraints import Choice
from lm import MAX_CHARS, LanguageModel
from search import best_first

TOP = 15
WEIGHTS = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)


def candidates(lm, tree, items, path):
    """Для каждого описания: ответ по первым 1500 символам и 15 лучших строк по полному тексту."""
    head = lm.encode('Культура:')
    rows = []
    with open(path, 'w', encoding='utf-8') as f:
        for item in items:
            row = {'code': item['code'], 'crop': item['crop']}
            for name, limit, count in (('full', None, TOP), ('cut', MAX_CHARS, 1)):
                if name == 'cut' and len(item['description']) <= MAX_CHARS:
                    row['cut'] = row['full'][:1]                    # текст тот же самый
                    continue
                lm.max_chars = limit
                context = lm.read(lm.prompt(item['description']) + head)
                row[name] = [[lm.decode(tokens).strip(), score]
                             for tokens, score in islice(best_first(context, tree), count)]
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            if len(rows) % 50 == 0:
                print(path, len(rows), flush=True)
    return rows


def answers(rows, prior, weight):
    return [max(r['full'], key=lambda p: p[1] + weight * prior[p[0]])[0] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='model/best')
    ap.add_argument('--results', default='results', help='папка для ответов модели')
    args = ap.parse_args()

    lm = LanguageModel(args.model)
    crops = load_crops()
    tree = Choice(crops, lm.encode)
    with open('data/registry.csv', encoding='utf-8') as f:
        number = Counter(r['crop'] for r in csv.DictReader(f) if int(r['year']) <= 2021)
    prior = {c: math.log(number[c] + 0.5) for c in crops}

    dev = candidates(lm, tree, load('dev'), f'{args.results}/top_dev.jsonl')
    right = {w: sum(a == r['crop'] for a, r in zip(answers(dev, prior, w), dev)) for w in WEIGHTS}
    weight = max(right, key=right.get)
    print('настроечная: 1500 символов', sum(r['cut'][0][0] == r['crop'] for r in dev), 'вес: верно', right, 'выбран', weight, flush=True)

    second = candidates(lm, tree, load('second'), f'{args.results}/top_second.jsonl')
    flags = {'cut': [r['cut'][0][0] == r['crop'] for r in second],
             'full': [r['full'][0][0] == r['crop'] for r in second],
             'prior': [a == r['crop'] for a, r in zip(answers(second, prior, weight), second)]}
    with open(f'{args.results}/improve.json', 'w', encoding='utf-8') as f:
        json.dump({'dev_n': len(dev), 'dev_cut': sum(r['cut'][0][0] == r['crop'] for r in dev), 'dev': right,
                   'weight': weight, 'codes': [r['code'] for r in second], 'right': flags}, f, ensure_ascii=False, indent=1)
    print('вторая проверка:', len(second), {k: sum(v) for k, v in flags.items()})


if __name__ == '__main__':
    main()
