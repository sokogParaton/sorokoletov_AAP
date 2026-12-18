"""Список страниц для второй проверки: все сорта 2023 и 2024 годов, не попавшие в первую.

Сорта 40 культур, отложенных для отдельного опыта, не берутся.
"""
import csv
import json
import random

from sample_pages import BASE, slug


def load(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f] if path.endswith('.jsonl') else list(csv.DictReader(f))


def main():
    asked = {r['code'] for r in load('data/pages_to_fetch.csv')}
    hidden = {x['crop'] for x in load('data/new_crops.jsonl')}
    items = [r for r in load('data/registry.csv') if int(r['year']) >= 2023 and r['code'] not in asked]
    chosen = [r for r in items if r['crop'] not in hidden]
    random.Random(2027).shuffle(chosen)
    with open('data/pages_to_fetch_2.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['split', 'code', 'name', 'crop', 'year', 'regions', 'url'])
        for r in chosen:
            url = f"{BASE}{slug(r['name'] + ' ' + r['crop'])}-{r['code']}/"
            w.writerow(['second', r['code'], r['name'], r['crop'], r['year'], r['regions'], url])
    print('страниц', len(chosen), 'пропущено сортов отложенных культур', len(items) - len(chosen))


if __name__ == '__main__':
    main()
