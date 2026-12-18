"""Как растет время и меняется точность, если справочник увеличивать.

К 591 культуре добавляются посторонние строки: названия сортов из реестра.
"""
import argparse
import csv
import json
import random
import statistics

from cards import load_crops
from constraints import Choice
from evaluate import normal, now
from lm import LanguageModel
from search import beam, best_first, greedy


def names():
    with open('data/registry.csv', encoding='utf-8') as f:
        found = sorted({row['name'] for row in csv.DictReader(f)})
    random.Random(2026).shuffle(found)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='model/best')
    ap.add_argument('--limit', type=int, default=50)
    ap.add_argument('--out', default='results/scale.json')
    args = ap.parse_args()

    lm = LanguageModel(args.model)
    crops = load_crops()
    extra = [n for n in names() if n not in set(crops)]
    with open('data/test.jsonl', encoding='utf-8') as f:
        items = [json.loads(line) for line in f]
    items = random.Random(2026).sample(items, args.limit)
    head = lm.encode('Культура:')
    rows = []
    for size in (len(crops), 1000, 3000, 10000, len(crops) + len(extra)):
        tree = Choice(crops + extra[:size - len(crops)], lm.encode)
        methods = {'greedy': lambda c: greedy(c, tree), 'beam': lambda c: beam(c, tree, 4)[0],
                   'best': lambda c: next(best_first(c, tree))[0]}
        seconds, calls, right = ({m: [] for m in methods} for _ in range(3))
        for item in items:
            context = lm.read(lm.prompt(item['description']) + head)
            start = context.mark()
            for name, run in methods.items():
                context.back(start)
                before, t = lm.calls, now()
                tokens = run(context)
                seconds[name].append(now() - t)
                calls[name].append(lm.calls - before)
                right[name].append(normal(lm.decode(tokens)) == normal(item['crop']))
        rows.append({'size': size, 'nodes': len(tree.trie), **{
            m: {'ms': 1000 * statistics.median(seconds[m]), 'calls': statistics.mean(calls[m]),
                'right': statistics.mean(right[m])} for m in methods}})
        print(rows[-1], flush=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump({'descriptions': len(items), 'rows': rows}, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
