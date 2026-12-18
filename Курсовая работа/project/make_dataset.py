"""Собирает обучающую, настроечную и проверочные выборки из реестра и описаний."""
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict

from cards import REGIONS, RIPENESS

PAGES, SECOND, REGISTRY = 'data/pages.jsonl', 'data/pages_2.jsonl', 'data/registry.csv'
NEW_CROPS = 40          # столько культур целиком убираем из обучения


def ripeness(traits):
    found = re.search(r'Срок созревания \(гр\. спелости\): (.+)', traits or '')
    if not found:
        return 'не указан'
    value = re.sub(r'\( ', '(', found.group(1).strip())
    if value not in RIPENESS:
        raise ValueError(value)
    return value


def read_pages(path, registry):
    """Собирает примеры из загруженных страниц, пустые и короткие описания пропускает."""
    parts, skipped = defaultdict(list), Counter()
    with open(path, encoding='utf-8') as f:
        for line in f:
            page = json.loads(line)
            record = registry[page['code']]
            text = page.get('description', '')
            if len(text) < 80:
                skipped['короткое или пустое описание'] += 1
                continue
            if not page['crop_page'].startswith(record['crop']):
                skipped['культура на сайте и в PDF разная'] += 1
                continue
            parts[page['split']].append({
                'code': page['code'], 'name': record['name'], 'year': int(record['year']),
                'description': text, 'crop': record['crop'], 'ripeness': ripeness(page.get('traits')),
                'regions': [REGIONS[r] for r in record['regions'].split(', ')]})
    print(path, 'пропущено:', dict(skipped))
    return parts


def main():
    with open(REGISTRY, encoding='utf-8') as f:
        registry = {r['code']: r for r in csv.DictReader(f)}
    parts = read_pages(PAGES, registry)
    if os.path.exists(SECOND):
        parts.update(read_pages(SECOND, registry))

    rnd = random.Random(2026)
    busy = {x['crop'] for x in parts['test'] + parts['dev']}
    sizes = Counter(x['crop'] for x in parts['train'])
    candidates = sorted(c for c, n in sizes.items() if c not in busy and n >= 3)
    new = set(rnd.sample(candidates, min(NEW_CROPS, len(candidates))))
    parts['new_crops'] = [x for x in parts['train'] if x['crop'] in new]
    parts['train'] = [x for x in parts['train'] if x['crop'] not in new]

    seen = {x['crop'] for x in parts['train']}
    for name in ('train', 'dev', 'test', 'new_crops', 'second'):
        items = parts[name]
        with open(f'data/{name}.jsonl', 'w', encoding='utf-8') as f:
            for x in items:
                f.write(json.dumps(x, ensure_ascii=False) + '\n')
        years = [x['year'] for x in items]
        print(f"{name}: {len(items)} описаний, {len({x['crop'] for x in items})} культур,",
              f'годы {min(years)}-{max(years)},' if years else '',
              'культуры нет в обучении:', sum(x['crop'] not in seen for x in items))


if __name__ == '__main__':
    main()
