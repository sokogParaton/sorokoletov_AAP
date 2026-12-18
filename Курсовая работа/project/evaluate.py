"""Сравнивает способы получить поле «Культура» на размеченных описаниях.

Подсказка читается один раз, затем каждый способ продолжает ее со строки
«Культура:». Ответы, время и число обращений к модели пишутся в results.
"""
import argparse
import csv
import json
import time
from collections import defaultdict

import torch
from rapidfuzz.distance import Levenshtein

from cards import load_crops
from constraints import Choice
from lm import MAX_CHARS, LanguageModel, wait
from search import beam, best_first, free, greedy

ATTEMPTS = 5


def normal(text):
    """Регистр, буква «ё», лишние пробелы и точка в конце ошибкой не считаются."""
    return ' '.join(text.lower().replace('ё', 'е').split()).rstrip('.')


def now():
    wait()
    return time.perf_counter()


class Methods:
    def __init__(self, lm, crops):
        self.lm, self.crops = lm, crops
        self.known = {normal(c): c for c in crops}
        self.tree = Choice(crops, lm.encode)
        self.rnd = torch.Generator().manual_seed(2026)
        with open('data/registry.csv', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.group_of = {r['code']: r['group'] for r in rows}
        in_group = defaultdict(set)
        for r in rows:
            in_group[r['group']].add(r['crop'])
        self.group_trees = {g: Choice(sorted(names), lm.encode) for g, names in in_group.items()}
        self.code = None            # код сорта, описание которого сейчас разбирается

    def text(self, tokens):
        return self.lm.decode([t for t in tokens if t != self.lm.eos]).split('\n')[0].strip()

    def free(self, context):
        return {'answer': self.text(free(context, self.lm.stop))}

    def retry(self, context):
        """Первая попытка обычная, следующие со случайным выбором токена."""
        start = context.mark()
        answer = self.text(free(context, self.lm.stop))
        tries = 1
        while normal(answer) not in self.known and tries < ATTEMPTS:
            context.back(start)
            answer = self.text(free(context, self.lm.stop, temperature=0.7, generator=self.rnd))
            tries += 1
        return {'answer': answer, 'tries': tries}

    def nearest(self, context):
        raw = self.text(free(context, self.lm.stop))
        best = min(self.known, key=lambda c: Levenshtein.distance(normal(raw), c))
        return {'answer': self.known[best], 'raw': raw}

    def greedy(self, context):
        tokens = greedy(context, self.tree)
        return {'answer': self.text(tokens), 'length': len(tokens)}

    def beam(self, context):
        tokens, score = beam(context, self.tree, 4)
        return {'answer': self.text(tokens), 'score': score}

    def best(self, context):
        """Время и число обращений считаются до первой строки, следующие две нужны для оценки уверенности."""
        calls, t = self.lm.calls, now()
        search = best_first(context, self.tree)
        top = [next(search)]
        seconds, calls = now() - t, self.lm.calls - calls
        top += [next(search), next(search)]
        return {'answer': self.text(top[0][0]), 'top': [[self.text(tokens), score] for tokens, score in top],
                'seconds': seconds, 'calls': calls}

    def group(self, context):
        """Группа растений известна заранее: вместо полного справочника берется ее часть."""
        tokens, score = next(best_first(context, self.group_trees[self.group_of[self.code]]))
        return {'answer': self.text(tokens), 'score': score}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='model/best')
    ap.add_argument('--data', default='data/test.jsonl')
    ap.add_argument('--methods', default='free,retry,nearest,greedy,beam,best,group')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--longer-than', type=int, default=0, help='брать только описания длиннее этого числа символов')
    ap.add_argument('--full-text', action='store_true', help='читать описание целиком, а не первые 1500 символов')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    lm = LanguageModel(args.model, max_chars=None if args.full_text else MAX_CHARS)
    run = Methods(lm, load_crops())
    with open(args.data, encoding='utf-8') as f:
        items = [x for x in map(json.loads, f) if len(x['description']) > args.longer_than]
    items = items[:args.limit or None]
    head = lm.encode('Культура:')
    lm.read(lm.prompt(items[0]['description']) + head)          # первый запуск медленный, его не считаем
    right = {m: 0 for m in args.methods.split(',')}
    with open(args.out, 'w', encoding='utf-8') as f:
        for n, item in enumerate(items, 1):
            prompt = lm.prompt(item['description']) + head
            run.code = item['code']
            t = now()
            context = lm.read(prompt)
            row = {'code': item['code'], 'crop': item['crop'], 'prompt': len(prompt), 'read': now() - t}
            start = context.mark()
            for name in right:
                context.back(start)
                calls, t = lm.calls, now()
                result = getattr(run, name)(context)
                result.setdefault('seconds', now() - t)
                result.setdefault('calls', lm.calls - calls)
                result['valid'] = normal(result['answer']) in run.known
                result['right'] = normal(result['answer']) == normal(item['crop'])
                right[name] += result['right']
                row[name] = result
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            if n % 50 == 0 or n == len(items):
                print(n, {m: round(k / n, 3) for m, k in right.items()}, flush=True)


if __name__ == '__main__':
    main()
