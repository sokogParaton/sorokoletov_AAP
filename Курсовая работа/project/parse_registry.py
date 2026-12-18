"""Разбор PDF Государственного реестра сортов в таблицу registry.csv.

Строки раздела I стоят в фиксированных колонках, поэтому слова
раскладываются по столбцам по координате x.
"""
import csv
import re
from collections import Counter

import pymupdf

PDF = 'data/raw/reestr_tom1_2024-05-31.pdf'
OUT = 'data/registry.csv'

# левые границы столбцов: код, название, год, регионы, оригинатор
CODE, NAME, YEAR, REGIONS, OWNER = 62, 88, 170, 186, 228
# звездочка означает всю страну, числа это регионы, римские цифры это световые зоны
REGION_ORDER = ['*'] + [str(i) for i in range(1, 13)] + ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII']


def page_lines(page):
    """Слова страницы, сгруппированные в строки по координате y."""
    rows = []
    for x0, y0, x1, y1, word, *_ in sorted(page.get_text('words'), key=lambda w: (w[1], w[0])):
        for row in reversed(rows[-3:]):
            if abs(row[0] - y0) <= 2.2:
                row[1].append((x0, word))
                break
        else:
            rows.append((y0, [(x0, word)]))
    return [(y, sorted(ws)) for y, ws in rows]


def cell(words, left, right):
    return ' '.join(w for x, w in words if left <= x < right)


def merge(rows):
    """Сорт, допущенный отдельно на зерно и на силос, записан двумя строками
    с одним кодом. Такие строки объединяются вместе с регионами."""
    records = {}
    for row in rows:
        found = set(re.findall(r'\*|\d+|[IV]+', row['regions']))
        record = records.setdefault(row['code'], {**row, 'regions': set()})
        record['regions'] |= found
    for record in records.values():
        record['regions'] = ', '.join(r for r in REGION_ORDER if r in record['regions'])
    return records


def parse(pdf=PDF):
    rows = []
    last = crop = latin = group = None
    started = False
    for page in pymupdf.open(pdf):
        text = page.get_text()
        if 'I. Сорта и гибриды растений, включенные' in text:
            started = True
        if 'II. Родительские компоненты гибридов' in text:
            break
        if not started:
            continue
        for y, words in page_lines(page):
            if y < 40:
                continue
            line = ' '.join(w for _, w in words)
            left = words[0][0]
            code = cell(words, CODE, NAME)
            year = cell(words, YEAR, REGIONS)
            if re.fullmatch(r'\d{7}', code) and re.fullmatch(r'\d{4}', year):
                last = {'code': code, 'name': cell(words, NAME, YEAR),
                        'crop': crop, 'latin': latin, 'group': group,
                        'year': int(year), 'regions': cell(words, REGIONS, OWNER)}
                rows.append(last)
            elif left < 62 and ' ( ' in line and words[0][1] != '®':
                crop, latin = line.split(' ( ', 1)
                latin = latin.removesuffix(' )')
            elif left < 62 and re.fullmatch(r'[А-Я][а-я\-]+( [а-я\-]+){0,3}', line):
                group = line
            elif last and not code and not year and left >= NAME:
                name = cell(words, NAME, YEAR)
                regions = cell(words, REGIONS, OWNER)
                if name and 'Название' not in name:
                    last['name'] += ' ' + name
                if re.fullmatch(r'[\dIV, ]+', regions):
                    last['regions'] += ' ' + regions
    records = merge(rows)
    # у двух соседних записей перенос в PDF набран выше строки с кодом, правим вручную
    records['8954339'].update(name='ДОНСКАЯ ВЫСОКОРОСЛАЯ 2', regions='7')
    records['8558137'].update(name='ДОРКА МГТ', regions='2, 3, 4, 5, 7, 11')
    return list(records.values())


if __name__ == '__main__':
    records = parse()
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print('сортов:', len(records))
    print('культур:', len({r['crop'] for r in records}))
    print('групп:', len({r['group'] for r in records}))
    print('в каждой группе:', dict(Counter(r['group'] for r in records)))
