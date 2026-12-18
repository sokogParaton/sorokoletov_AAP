"""Загрузка описаний сортов с сайта gossortrf.ru.

Запросы идут по одному с паузой, запрещенные в robots.txt адреса не
используются. Страниц, которых на сайте нет (код 404), просто нет в выдаче.
Повторный запуск продолжает с места остановки.

    python fetch_pages.py [data/pages_to_fetch_2.csv]
"""
import csv
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

LIST = sys.argv[1] if len(sys.argv) > 1 else 'data/pages_to_fetch.csv'
OUT = LIST.replace('pages_to_fetch', 'pages').replace('.csv', '.jsonl')
PAUSE = 0.6
AGENT = 'Mozilla/5.0 (compatible; study-project/1.0)'
FIELDS = {'Культура': 'crop_page', 'Группа': 'group', 'Описание': 'description',
          'Характеристики': 'traits', 'Год включения в реестр допущенных': 'year_page',
          'Регион(ы)': 'regions_page'}


def get(url):
    request = urllib.request.Request(url, headers={'User-Agent': AGENT})
    with urllib.request.urlopen(request, timeout=30) as answer:
        return answer.read().decode('utf-8', errors='replace')


def clean(fragment):
    text = re.sub(r'</span>|<br\s*/?>', '\n', fragment)
    text = html.unescape(re.sub(r'<[^>]+>', '', text))
    lines = (re.sub(r'\s+', ' ', line).strip() for line in text.split('\n'))
    return '\n'.join(line for line in lines if line)


def extract(page):
    result = {}
    for item in re.findall(r'<li>\s*<span class="sort-detail__label">(.*?)</li>', page, re.S):
        label, _, value = item.partition('</span>')
        key = FIELDS.get(clean(label))
        if key and key not in result:
            result[key] = clean(value)
    return result


def main():
    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding='utf-8') as f:
            done = {json.loads(line)['code'] for line in f}
    with open(LIST, encoding='utf-8') as f:
        todo = [r for r in csv.DictReader(f) if r['code'] not in done]
    print('осталось страниц:', len(todo), flush=True)
    errors = missing = 0
    with open(OUT, 'a', encoding='utf-8') as out:
        for i, row in enumerate(todo, 1):
            try:
                row.update(extract(get(row['url'])))
                errors = 0
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
                missing += 1
                time.sleep(PAUSE)
                continue
            except OSError as e:
                errors += 1
                print('ошибка', row['url'], e, flush=True)
                if errors >= 10:
                    raise SystemExit('десять ошибок подряд, останавливаюсь')
                time.sleep(10)
                continue
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            out.flush()
            if i % 200 == 0:
                print(i, 'нет на сайте:', missing, time.strftime('%H:%M:%S'), flush=True)
            time.sleep(PAUSE)


if __name__ == '__main__':
    main()
