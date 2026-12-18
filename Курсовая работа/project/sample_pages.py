"""Выбор сортов, для которых нужны описания с сайта Госсорткомиссии.

Деление по году включения в реестр: учимся на старых сортах (до 2021 года),
настраиваемся на сортах 2022 года, проверяем на новых (2023 и 2024 годы).
"""
import csv
import random
import re
from collections import defaultdict

BASE = ('https://gossortrf.ru/registry/gosudarstvennyy-reestr-selektsionnykh-dostizheniy-'
        'dopushchennykh-k-ispolzovaniyu-tom-1-sorta-rasteni/')
TRANSLIT = dict(zip('абвгдеёжзийклмнопрстуфхцчшщъыьэюя',
                    'a b v g d e ye zh z i y k l m n o p r s t u f kh ts ch sh shch _ y _ e yu ya'.split()))
PER_CROP, EXTRA = 10, 500
N_DEV, N_TEST = 220, 800


def slug(text):
    """Имя страницы на сайте: транслитерация, все прочие символы заменены дефисом."""
    out = ''.join(TRANSLIT.get(ch, ch if ch.isascii() and ch.isalnum() else '-') for ch in text.lower())
    return re.sub(r'-+', '-', out.replace('_', '')).strip('-')


def main():
    rnd = random.Random(2026)
    with open('data/registry.csv', encoding='utf-8') as f:
        records = list(csv.DictReader(f))

    by_crop = defaultdict(list)
    for r in records:
        if int(r['year']) <= 2021:
            by_crop[r['crop']].append(r)
    train, rest = [], []
    for items in by_crop.values():
        rnd.shuffle(items)
        train += items[:PER_CROP]
        rest += items[PER_CROP:]
    train += rnd.sample(rest, EXTRA)
    rnd.shuffle(train)
    dev = rnd.sample([r for r in records if r['year'] == '2022'], N_DEV)
    test = rnd.sample([r for r in records if int(r['year']) >= 2023], N_TEST)

    with open('data/pages_to_fetch.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['split', 'code', 'name', 'crop', 'year', 'regions', 'url'])
        for split, items in (('test', test), ('dev', dev), ('train', train)):
            for r in items:
                url = f"{BASE}{slug(r['name'] + ' ' + r['crop'])}-{r['code']}/"
                w.writerow([split, r['code'], r['name'], r['crop'], r['year'], r['regions'], url])
    print('train', len(train), 'dev', len(dev), 'test', len(test))
    print('культур: в train', len({r['crop'] for r in train}), ', в test', len({r['crop'] for r in test}))


if __name__ == '__main__':
    main()
