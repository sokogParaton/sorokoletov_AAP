"""Показывает метод на одном описании.

python demo.py                     случайное описание из проверочной выборки
python demo.py --code 8757521      описание сорта с этим кодом
python demo.py --text "Гибрид..."  свое описание
python demo.py --steps             показать, из чего модель выбирала на каждом шаге
"""
import argparse
import json
import math
import random

from cards import load_crops
from constraints import Choice
from eval_card import template
from lm import LanguageModel
from search import best_first, forced, free, greedy, scores


def show_steps(lm, context, tree):
    """Жадный спуск по дереву с печатью лучших вариантов на каждой развилке."""
    chain, state = forced(tree, tree.start)
    logp = context.last
    while not tree.finished(state):
        allowed = tree.allowed(state)
        values = scores(logp, allowed)
        order = sorted(range(len(allowed)), key=lambda i: -values[i])
        best = ', '.join(f'{lm.decode([allowed[i]])!r} {math.exp(values[i]):.3f}' for i in order[:4])
        print(f'  можно {len(allowed):3d} из {len(logp)} токенов: {best}')
        token = allowed[order[0]]
        chain, state = forced(tree, tree.step(state, token))
        if chain:
            print(f'  дальше без модели: {lm.decode(chain)!r}')
        logp = context.extend([token] + chain)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='model/best')
    ap.add_argument('--code')
    ap.add_argument('--text')
    ap.add_argument('--steps', action='store_true')
    args = ap.parse_args()

    text, known = args.text, None
    if text is None:
        with open('data/test.jsonl', encoding='utf-8') as f:
            items = [json.loads(line) for line in f]
        known = next(x for x in items if x['code'] == args.code) if args.code else random.choice(items)
        text = known['description']
    print('ОПИСАНИЕ\n' + text + '\n')

    lm = LanguageModel(args.model, max_chars=None)
    crops = load_crops()
    tree = Choice(crops, lm.encode)
    context = lm.read(lm.prompt(text))
    start = context.mark()
    print('КАРТОЧКА (генерация по дереву)\n' + lm.decode(greedy(context, template(lm, crops))))

    context.back(start)
    context.extend(lm.encode('Культура:'))
    start = context.mark()
    print('Без дерева модель написала бы культуру так:', lm.decode(free(context, lm.stop)).strip())
    context.back(start)
    print('Самые вероятные строки справочника:')
    search = best_first(context, tree)
    for _ in range(3):
        tokens, score = next(search)
        print(f'  {lm.decode(tokens).strip()}: {math.exp(score):.3f}')
    if args.steps:
        print('Ход генерации:')
        show_steps(lm, context, tree)
    if known:
        print('\nВ РЕЕСТРЕ:', known['crop'], '|', known['ripeness'], '|', ', '.join(known['regions']))


if __name__ == '__main__':
    main()
