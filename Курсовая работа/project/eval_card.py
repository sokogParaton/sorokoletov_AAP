"""Вся карточка целиком: обычная генерация против генерации по шаблону с деревьями."""
import argparse
import json

from cards import REGIONS, RIPENESS, load_crops, read_card
from constraints import Choice, Literal, Template, UniqueList
from evaluate import normal, now
from lm import MAX_CHARS, LanguageModel
from search import free, greedy


def template(lm, crops):
    return Template(Literal('Культура:', lm.encode), Choice(crops, lm.encode),
                    Literal('Срок созревания:', lm.encode), Choice(RIPENESS, lm.encode),
                    Literal('Регионы:', lm.encode), UniqueList(list(REGIONS.values()), lm.encode))


def check(text, item, crops):
    """Что в карточке допустимо по справочникам и что совпало с реестром."""
    card = read_card(text)
    if card is None:
        return {'form': False}
    regions = [normal(r) for r in card['regions']]
    valid = {'crop': normal(card['crop']) in crops,
             'ripeness': normal(card['ripeness']) in {normal(r) for r in RIPENESS},
             'regions': set(regions) <= {normal(r) for r in REGIONS.values()} and len(set(regions)) == len(regions)}
    right = {'crop': normal(card['crop']) == normal(item['crop']),
             'ripeness': normal(card['ripeness']) == normal(item['ripeness']),
             'regions': set(regions) == {normal(r) for r in item['regions']}}
    return {'form': True, 'valid': valid, 'right': right}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='model/best')
    ap.add_argument('--data', default='data/test.jsonl')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--full-text', action='store_true', help='читать описание целиком, а не первые 1500 символов')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    lm = LanguageModel(args.model, max_chars=None if args.full_text else MAX_CHARS)
    crops = load_crops()
    known = {normal(c) for c in crops}
    form = template(lm, crops)
    with open(args.data, encoding='utf-8') as f:
        items = [json.loads(line) for line in f]
    items = items[:args.limit or None]
    lm.read(lm.prompt(items[0]['description']))
    with open(args.out, 'w', encoding='utf-8') as f:
        for n, item in enumerate(items, 1):
            context = lm.read(lm.prompt(item['description']))
            start, row = context.mark(), {'code': item['code']}
            for name, run in (('free', lambda: free(context, {lm.eos}, limit=150)),
                              ('tree', lambda: greedy(context, form))):
                context.back(start)
                calls, t = lm.calls, now()
                tokens = run()
                seconds = now() - t
                text = lm.decode([x for x in tokens if x != lm.eos])
                row[name] = {'text': text, 'tokens': len(tokens), 'seconds': seconds, 'calls': lm.calls - calls,
                             **check(text, item, known)}
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            if n % 50 == 0 or n == len(items):
                print(n, 'карточек', flush=True)


if __name__ == '__main__':
    main()
