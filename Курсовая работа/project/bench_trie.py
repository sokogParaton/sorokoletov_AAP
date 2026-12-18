"""Измеряет префиксное дерево на справочниках разного размера.

Нужен только токенизатор, модель не загружается. Для каждого размера
справочника замеряются: время кодирования, построения TokenTrie и CompactTrie,
число узлов, память и время одного шага allowed + step. Для сравнения
время шага измеряется и без дерева: перебором всех строк справочника.
Результат пишется в results/bench_trie.json.
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import argparse
import csv
import json
import platform
import random
import statistics
import subprocess
import time
import tracemalloc

from transformers import AutoTokenizer

from lm import BASE
from trie import ROOT, CompactTrie, TokenTrie

SIZES = [10, 30, 100, 300, 1000, 3000, 10000, None]   # None: все различные названия
REPEATS = 5
WALK_STRINGS = 1000    # строк в проходе для дерева
WALK_PASSES = 3        # проходов по этим строкам за один повтор
SCAN_BUDGET = 30000    # строк в проходе без дерева: SCAN_BUDGET / размер, от 20 до 1000
OUT = 'results/bench_trie.json'


def load_names(path='data/registry.csv'):
    """Различные названия сортов в случайном, но всегда одном и том же порядке."""
    with open(path, encoding='utf-8') as f:
        names = sorted({row['name'] for row in csv.DictReader(f)})
    random.Random(2026).shuffle(names)
    return names


def median_time(action):
    """Медиана времени action() за REPEATS запусков, в секундах."""
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        action()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def encode_all(tokenizer, names):
    return [tokenizer.encode(f' {name}\n', add_special_tokens=False) for name in names]


def build_trie(sequences, names):
    trie = TokenTrie()
    for tokens, name in zip(sequences, names):
        trie.insert(tokens, name)
    return trie


def memory_of(make):
    """Сколько байт занимает объект, который возвращает make(). Объект возвращается тоже."""
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    result = make()
    after = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    return result, after - before


def tree_stats(trie, sequences):
    """Число узлов, сумма длин строк, ветвление и доля узлов с одним ребенком."""
    counts = [len(children) for children in trie.children]
    with_children = [c for c in counts if c > 0]
    several = [c for c in counts if c > 1]
    return {
        'nodes': len(trie),
        'tokens': sum(len(tokens) for tokens in sequences),
        'branching': sum(several) / len(several) if several else 0.0,
        'single': sum(1 for c in with_children if c == 1) / len(with_children),
    }


def walk_tree(tree, walk):
    """Проходит по всем строкам walk и возвращает число шагов."""
    steps = 0
    for tokens in walk:
        node = ROOT
        for token in tokens:
            tree.allowed(node)
            node = tree.step(node, token)
            steps += 1
    return steps


def walk_scan(sequences, walk):
    """То же без дерева: на каждом шаге просматриваются все строки."""
    steps = 0
    for tokens in walk:
        for n, token in enumerate(tokens):
            prefix = tokens[:n]
            {s[n] for s in sequences if len(s) > n and s[:n] == prefix}
            steps += 1
    return steps


def check_same(trie, compact, sequences, scan_walk):
    """Все три способа должны разрешать одни и те же токены на каждом шаге."""
    for tokens in scan_walk:
        node_dict = node_compact = ROOT
        for n, token in enumerate(tokens):
            prefix = tokens[:n]
            by_scan = {s[n] for s in sequences if len(s) > n and s[:n] == prefix}
            assert set(trie.allowed(node_dict)) == by_scan
            assert set(compact.allowed(node_compact)) == by_scan
            node_dict = trie.step(node_dict, token)
            node_compact = compact.step(node_compact, token)


def step_time_us(action, steps):
    """Медиана времени одного шага в микросекундах."""
    return median_time(action) / steps * 1e6


def measure(tokenizer, names):
    """Все измерения для одного справочника."""
    tokenize_s = median_time(lambda: encode_all(tokenizer, names))
    sequences = encode_all(tokenizer, names)         # до замеров памяти и шагов

    build_s = median_time(lambda: build_trie(sequences, names))
    trie = build_trie(sequences, names)
    compact_s = median_time(lambda: CompactTrie(trie))
    compact = CompactTrie(trie)

    _, dict_bytes = memory_of(lambda: build_trie(sequences, names))
    _, compact_bytes = memory_of(lambda: CompactTrie(trie))

    rng = random.Random(2026)
    walk = rng.sample(sequences, min(WALK_STRINGS, len(sequences)))
    scan_walk = walk[:min(len(walk), max(20, min(1000, SCAN_BUDGET // len(sequences))))]
    check_same(trie, compact, sequences, scan_walk)

    def many_passes(tree):
        return sum(walk_tree(tree, walk) for _ in range(WALK_PASSES))

    steps = many_passes(trie)
    scan_steps = walk_scan(sequences, scan_walk)
    row = {
        'size': len(names),
        'tokenize_s': tokenize_s,
        'build_s': build_s,
        'compact_s': compact_s,
        **tree_stats(trie, sequences),
        'dict_bytes': dict_bytes,
        'compact_bytes': compact_bytes,
        'arrays_bytes': compact.token.itemsize * (len(compact.token) + len(compact.first)),
        'step_dict_us': step_time_us(lambda: many_passes(trie), steps),
        'step_compact_us': step_time_us(lambda: many_passes(compact), steps),
        'step_scan_us': step_time_us(lambda: walk_scan(sequences, scan_walk), scan_steps),
        'scan_strings': len(scan_walk),
    }
    return row


def machine():
    cpu = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'],
                         capture_output=True, text=True).stdout.strip()
    return f'{cpu or platform.processor()}, Python {platform.python_version()}'


COLUMNS = [
    ('size', 'размер', '{:d}'), ('tokenize_s', 'токен., с', '{:.3f}'),
    ('build_s', 'дерево, с', '{:.3f}'), ('compact_s', 'компакт., с', '{:.3f}'),
    ('nodes', 'узлов', '{:d}'), ('tokens', 'токенов', '{:d}'),
    ('branching', 'ветвл.', '{:.2f}'), ('single', 'один реб.', '{:.2f}'),
    ('dict_bytes', 'dict, КБ', '{:.0f}'), ('compact_bytes', 'compact, КБ', '{:.0f}'),
    ('arrays_bytes', 'массивы, КБ', '{:.0f}'),
    ('step_dict_us', 'шаг dict, мкс', '{:.2f}'), ('step_compact_us', 'шаг compact, мкс', '{:.2f}'),
    ('step_scan_us', 'шаг перебор, мкс', '{:.1f}'),
]


def show(rows):
    cells = [[title for _, title, _ in COLUMNS]]
    for row in rows:
        line = []
        for key, _, fmt in COLUMNS:
            value = row[key] / 1024 if key.endswith('_bytes') else row[key]
            line.append(fmt.format(value))
        cells.append(line)
    widths = [max(len(line[i]) for line in cells) for i in range(len(COLUMNS))]
    for line in cells:
        print('  '.join(cell.rjust(width) for cell, width in zip(line, widths)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', type=int, nargs='*', help='свои размеры вместо стандартных')
    parser.add_argument('--out', default=OUT)
    args = parser.parse_args()

    names = load_names()
    sizes = args.sizes if args.sizes else SIZES
    sizes = sorted({min(size or len(names), len(names)) for size in sizes})
    tokenizer = AutoTokenizer.from_pretrained(BASE)

    rows = []
    for size in sizes:
        rows.append(measure(tokenizer, names[:size]))
        print(f'размер {size} готов', flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump({'machine': machine(), 'rows': rows}, f, ensure_ascii=False, indent=1)
    show(rows)


if __name__ == '__main__':
    main()
