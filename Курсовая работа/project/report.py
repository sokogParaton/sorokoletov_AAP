"""Собирает из results все числа, которые приведены в тексте работы.

Ответы второй модели лежат в results/big, для них: python report.py --results results/big
"""
import argparse
import json
import math
import os
from collections import Counter
from statistics import mean, median

FOLDER = 'results'
METHODS = ['free', 'retry', 'nearest', 'greedy', 'beam', 'best', 'group']


def lines(name, folder=None):
    path = f'{folder or FOLDER}/{name}.jsonl'
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def wilson(k, n, z=1.96):
    """95-процентный доверительный интервал для доли."""
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [center - half, center + half]


def share(flags):
    flags = list(flags)
    return {'n': len(flags), 'k': sum(flags), 'share': mean(flags), 'ci': wilson(sum(flags), len(flags))}


def compare(a, b):
    """Критерий Мак-Немара (точный): сколько раз прав только первый и только второй способ."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    return {'only_first': only_a, 'only_second': only_b, 'p': p}


def crops(name):
    """Качество и скорость способов на одной выборке."""
    rows = lines(name)
    if not rows:
        return None
    out = {'n': len(rows), 'prompt': mean(r['prompt'] for r in rows), 'read_ms': 1000 * median(r['read'] for r in rows)}
    for m in METHODS:
        if m not in rows[0]:
            continue
        out[m] = {'right': share(r[m]['right'] for r in rows), 'valid': share(r[m]['valid'] for r in rows),
                  'ms': 1000 * median(r[m]['seconds'] for r in rows),
                  'ms_mean': 1000 * mean(r[m]['seconds'] for r in rows),
                  'calls': mean(r[m]['calls'] for r in rows), 'calls_max': max(r[m]['calls'] for r in rows)}
    return out


def lead(row):
    """Уверенность модели: отрыв первой строки от второй."""
    return row['best']['top'][0][1] - row['best']['top'][1][1]


def confidence(rows):
    """Точность среди самых уверенных ответов."""
    gap = [(lead(r), r['best']['right']) for r in rows]
    gap.sort(key=lambda g: -g[0])
    out = []
    for part in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        k = round(part * len(gap))
        out.append({'part': part, 'k': k, 'right': mean(g[1] for g in gap[:k]), 'gap': gap[k - 1][0]})
    return out


def passed(rows, curve, part=0.5):
    """Сколько ответов на новых культурах проходит порог, который на проверочной выборке проходит половина."""
    edge = next(c['gap'] for c in curve if c['part'] == part)
    sure = [r for r in rows if lead(r) >= edge]
    return {'n': len(rows), 'sure': len(sure), 'right': sum(r['best']['right'] for r in sure)}


def by_frequency(rows, svm):
    """Точность в зависимости от того, сколько примеров культуры было в обучении."""
    seen = Counter(x['crop'] for x in map(json.loads, open('data/train.jsonl', encoding='utf-8')))
    groups = [('0', 0, 0), ('1–4', 1, 4), ('5–9', 5, 9), ('10–14', 10, 14), ('15 и больше', 15, 10 ** 9)]
    out = []
    for name, low, high in groups:
        part = [r for r in rows if low <= seen[r['crop']] <= high]
        if part:
            out.append({'group': name, 'n': len(part), 'best': mean(r['best']['right'] for r in part),
                        'svm': mean(svm[r['code']] == r['crop'] for r in part)})
    return out


def card(name, part):
    """Карточка целиком: генерация с деревом и без него, рядом классификаторы на тех же описаниях."""
    rows = lines(name)
    if not rows:
        return None
    out = {'n': len(rows)}
    for m in ('free', 'tree'):
        good = [r[m] for r in rows]
        out[m] = {'form': share(g['form'] for g in good),
                  'valid': share(g['form'] and all(g['valid'].values()) for g in good),
                  'right': share(g['form'] and all(g['right'].values()) for g in good),
                  'ms': 1000 * median(g['seconds'] for g in good), 'calls': mean(g['calls'] for g in good),
                  'tokens': mean(g['tokens'] for g in good)}
        for field in ('crop', 'ripeness', 'regions'):
            out[m][f'valid_{field}'] = share(g['form'] and g['valid'][field] for g in good)
            out[m][f'right_{field}'] = share(g['form'] and g['right'][field] for g in good)
    place = {code: i for i, code in enumerate(part['codes'])}
    order = [place[r['code']] for r in rows]
    out['svm'] = {field: share(flags[i] for i in order) for field, flags in part['right'].items()}
    tree = [r['tree']['form'] and all(r['tree']['right'].values()) for r in rows]
    out['pairs'] = {f'tree-{k}': compare(tree, [part['right'][k][i] for i in order]) for k in ('card', 'card_rule')}
    return out


def check():
    rows = lines('check')
    if not rows:
        return None
    return {'n': len(rows),
            'same': sum(r['full']['top'][0][0] == r['best']['top'][0][0] for r in rows),
            'same_three': sum([t[0] for t in r['full']['top']] == [t[0] for t in r['best']['top']] for r in rows),
            'difference': max(abs(a[1] - b[1]) for r in rows for a, b in zip(r['full']['top'], r['best']['top'])),
            'greedy_is_best': sum(r['greedy'][0] == r['full']['top'][0][0] for r in rows),
            'beam_is_best': sum(r['beam'][0] == r['full']['top'][0][0] for r in rows),
            'library': sum(r['library'] for r in rows),
            'mass': mean(r['mass'] for r in rows), 'mass_min': min(r['mass'] for r in rows),
            'full_ms': 1000 * median(r['full']['seconds'] for r in rows), 'full_calls': mean(r['full']['calls'] for r in rows),
            'best_ms': 1000 * median(r['best']['seconds'] for r in rows), 'best_calls': mean(r['best']['calls'] for r in rows)}


SETS = ['crop_dev1', 'crop_dev2', 'crop_dev3', 'crop_dev4', 'crop_dev5', 'crop_dev', 'crop_test', 'crop_test_full',
        'crop_new', 'crop_base']


def improvements(part):
    """Вторая проверочная выборка: полный текст, поправка на частоту, классификатор."""
    with open(f'{FOLDER}/improve.json', encoding='utf-8') as f:
        data = json.load(f)
    assert data['codes'] == part['codes']
    right = {**data['right'], 'svm': part['right']['crop']}
    pairs = (('full', 'cut'), ('prior', 'full'), ('prior', 'cut'), ('svm', 'prior'))
    return {'weight': data['weight'], 'dev': data['dev'], **{k: share(v) for k, v in right.items()},
            'pairs': {f'{a}-{b}': compare(right[a], right[b]) for a, b in pairs}}


def long_texts(before, after):
    """Что изменилось в первой проверочной выборке, когда длинные описания прочитаны целиком."""
    with open('data/test.jsonl', encoding='utf-8') as f:
        long = {x['code'] for x in map(json.loads, f) if len(x['description']) > 1500}
    pairs = [(a, b) for a, b in zip(before, after) if a['code'] in long]
    wheat = [(a, b) for a, b in pairs if a['crop'] == 'Пшеница мягкая озимая']
    count = lambda rows: {'n': len(rows), 'cut': sum(a['best']['right'] for a, _ in rows),
                          'full': sum(b['best']['right'] for _, b in rows)}
    times = [lines(name) for name in ('long_cut', 'long_full')]
    return {'all': count(pairs), 'wheat': count(wheat),
            'read_ms': [1000 * median(r['read'] for r in rows) for rows in times if rows]}


def versus(svm):
    """Вторая модель против первой и классификатора на одних и тех же описаниях."""
    def whole(rows):
        return [r['tree']['form'] and all(r['tree']['right'].values()) for r in rows]

    def top(rows):
        return [r['best']['right'] for r in rows]

    def mixed(rows, right):
        """Каждое поле у того, кто в нем сильнее: культура у SVM, срок у языковой модели, регионы у правила."""
        return [a and r['tree']['right']['ripeness'] and b for a, r, b in zip(right['crop'], rows, right['regions_rule'])]

    with open('results/improve.json', encoding='utf-8') as f:
        first = json.load(f)['right']
    with open(f'{FOLDER}/improve.json', encoding='utf-8') as f:
        second = json.load(f)['right']
    crop, card = svm['parts']['test']['right'], svm['parts']['second']['right']
    sets = {'dev': (top(lines('crop_dev')), top(lines('crop_dev', 'results')), None),
            'test': (top(lines('crop_test')), top(lines('crop_test_full', 'results')), crop['crop']),
            'second': (second['full'], first['full'], card['crop']),
            'second_prior': (second['prior'], first['prior'], card['crop']),
            'new': (top(lines('crop_new')), top(lines('crop_new', 'results')), None),
            'card_test': (whole(lines('card_test')), whole(lines('card_test', 'results')), crop['card_rule']),
            'card_second': (whole(lines('card_second')), whole(lines('card_second_full', 'results')), card['card_rule']),
            'mixed_test': (mixed(lines('card_test'), crop), mixed(lines('card_test', 'results'), crop), crop['card_rule']),
            'mixed_second': (mixed(lines('card_second'), card), mixed(lines('card_second_full', 'results'), card),
                             card['card_rule'])}
    out = {}
    for name, (big, small, svm_right) in sets.items():
        out[name] = {'big': share(big), 'small': share(small), 'big-small': compare(big, small)}
        if svm_right:
            out[name].update({'svm': share(svm_right), 'big-svm': compare(big, svm_right)})
    return out


def main():
    global FOLDER
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=FOLDER, help='папка с ответами модели')
    FOLDER = ap.parse_args().results
    with open('results/baseline.json', encoding='utf-8') as f:
        svm = json.load(f)
    out = {name: crops(name) for name in SETS}
    out['check'] = check()
    out['card'] = card('card_test', svm['parts']['test'])
    out['card_second'] = card('card_second', svm['parts']['second'])
    out['card_second_full'] = card('card_second_full', svm['parts']['second'])

    test, part = lines('crop_test'), svm['parts']['test']
    right = part['right']['crop']
    assert [r['code'] for r in test] == part['codes']
    out['svm'] = {name: {'crop': share(p['right']['crop']), 'crop_1500': share(p['right']['crop_1500']),
                         'ms': 1000 * p['seconds'], 'frequent': p['frequent']} for name, p in svm['parts'].items()}
    best = [r['best']['right'] for r in test]
    out['pairs'] = {'best-svm': compare(best, right)}
    for m in ('free', 'retry', 'nearest', 'greedy', 'beam'):
        out['pairs'][f'best-{m}'] = compare(best, [r[m]['right'] for r in test])
    out['improve'] = improvements(svm['parts']['second'])
    if FOLDER == 'results':
        out['long'] = long_texts(test, lines('crop_test_full'))
    else:
        out['versus'] = versus(svm)
    out['confidence'] = confidence(test)
    out['confidence_new'] = passed(lines('crop_new'), out['confidence'])
    out['frequency'] = by_frequency(test, dict(zip(part['codes'], part['answers'])))
    out['either'] = mean(a or b for a, b in zip(best, right))
    with open(f'{FOLDER}/summary.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    for name in SETS:
        if out[name]:
            print(f"\n{name}: {out[name]['n']} описаний, подсказка {out[name]['prompt']:.0f} токенов, чтение {out[name]['read_ms']:.0f} мс")
            for m in METHODS:
                if m in out[name]:
                    x = out[name][m]
                    print(f"  {m:8s} верно {x['right']['share']:.1%} ({x['right']['k']}) [{x['right']['ci'][0]:.1%}; {x['right']['ci'][1]:.1%}]"
                          f"  допустимо {x['valid']['share']:.1%}  {x['ms']:.0f} мс  обращений {x['calls']:.2f} (до {x['calls_max']})")
    for name in ('svm', 'pairs', 'improve', 'long', 'either', 'confidence', 'confidence_new', 'frequency', 'check', 'card', 'card_second',
                 'card_second_full', 'versus'):
        print(f'\n{name}:', json.dumps(out.get(name), ensure_ascii=False))


if __name__ == '__main__':
    main()
