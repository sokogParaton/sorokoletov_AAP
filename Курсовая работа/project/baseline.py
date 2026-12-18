"""Базовые методы без языковой модели.

Каждое поле карточки заполняет свой классификатор: TF-IDF и линейный SVM.
Регионов у сорта может быть несколько, для них решается 20 отдельных задач
«да или нет». Кроме того, для регионов есть правило, написанное вручную:
в новых описаниях они обычно перечислены в первом же предложении.
"""
import json
import os
import re
import time
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_union
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

from cards import REGIONS

ZONES = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII']
ZONE = 'VII|VI|IV|V|III|II|I'
NAMES = {'1': r'(?<!-)\bСеверн(?:ому|ый|ом)\b', '2': 'Северо-?\\s?Западн', '3': r'Центральн(?:ому|ый|ом)\b',
         '4': 'Волго-?\\s?Вятск', '5': 'Центрально-?\\s?Ч[её]рнозем|ЦЧО|ЦЧР', '6': 'Северо-?\\s?Кавказск',
         '7': 'Средневолжск', '8': 'Нижневолжск', '9': r'\bУральск', '10': 'Западно-?\\s?Сибирск',
         '11': 'Восточно-?\\s?Сибирск', '12': 'Дальневосточн'}


def load(name):
    with open(f'data/{name}.jsonl', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def column(items, field):
    return [x[field] for x in items]


def vectorizer():
    """Признаки: слова, пары слов и сочетания из 3-5 букв."""
    return make_union(
        TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2)),
        TfidfVectorizer(sublinear_tf=True, analyzer='char_wb', ngram_range=(3, 5), max_features=200_000))


def best_c(train_x, train_y, dev_x, dev_y):
    """Параметр C подбирается на настроечной выборке."""
    score = {c: LinearSVC(C=c).fit(train_x, train_y).score(dev_x, dev_y) for c in (0.1, 0.3, 1, 3)}
    return max(score, key=score.get), score


class RegionClassifier:
    """Список регионов: все, за которые классификатор голосует, но хотя бы один."""

    def __init__(self, x, regions, c):
        self.names = MultiLabelBinarizer()
        self.model = OneVsRestClassifier(LinearSVC(C=c)).fit(x, self.names.fit_transform(regions))

    def predict(self, x):
        votes = self.model.decision_function(x)
        chosen = votes > 0
        chosen[np.arange(len(votes)), votes.argmax(axis=1)] = True
        return [set(self.names.classes_[row]) for row in chosen]


def regions_by_rule(text):
    """Ищет предложение про Госреестр и названия регионов или световых зон в нем."""
    sentences = re.split(r'(?<=[.\n])\s*(?=[А-ЯЁ])', text)
    part = next((s for s in sentences if re.search(r'Гос(?:ударственный\s+)?\s?реестр', s)), text[:300])
    zones = re.search(r'((?:[IVХ1-7]+(?:\s*[-–,и]\s*)?)+)\s*(?:-?\w*\s*)?световы?\w*\s+зон', part)
    if zones:
        found = set(re.findall(ZONE, zones.group(1)))
        for a, b in re.findall(rf'({ZONE})\s*[-–]\s*({ZONE})', zones.group(1)):
            found |= set(ZONES[ZONES.index(a):ZONES.index(b) + 1])
    else:
        found = {k for k, pattern in NAMES.items() if re.search(pattern, part)} or {'*'}
    return {REGIONS[k] for k in found}


def main():
    train, dev = load('train'), load('dev')
    make = vectorizer().fit(column(train, 'description'))
    train_x, dev_x = (make.transform(column(p, 'description')) for p in (train, dev))

    c, on_dev = best_c(train_x, column(train, 'crop'), dev_x, column(dev, 'crop'))
    crop = LinearSVC(C=c).fit(train_x, column(train, 'crop'))
    c_ripeness, _ = best_c(train_x, column(train, 'ripeness'), dev_x, column(dev, 'ripeness'))
    ripeness = LinearSVC(C=c_ripeness).fit(train_x, column(train, 'ripeness'))
    tries = {c: RegionClassifier(train_x, column(train, 'regions'), c) for c in (0.3, 1, 3, 10)}
    score = {c: np.mean([a == set(x['regions']) for a, x in zip(m.predict(dev_x), dev)]) for c, m in tries.items()}
    regions = tries[max(score, key=score.get)]
    frequent = Counter(column(train, 'crop')).most_common(1)[0][0]

    result = {'C': {'crop': c, 'ripeness': c_ripeness, 'regions': max(score, key=score.get)}, 'dev': on_dev,
              'rule_dev': float(np.mean([regions_by_rule(x['description']) == set(x['regions']) for x in dev])),
              'frequent': frequent, 'parts': {}}
    for name in ('test', 'new_crops', 'second'):
        if not os.path.exists(f'data/{name}.jsonl'):
            continue
        part = load(name)
        started = time.perf_counter()
        x = make.transform(column(part, 'description'))
        answers = crop.predict(x).tolist()
        seconds = (time.perf_counter() - started) / len(part)
        cut = make.transform([d[:1500] for d in column(part, 'description')])     # столько же видит языковая модель
        right = {'crop': [a == y for a, y in zip(answers, column(part, 'crop'))],
                 'crop_1500': [a == y for a, y in zip(crop.predict(cut), column(part, 'crop'))],
                 'ripeness': [a == y for a, y in zip(ripeness.predict(x), column(part, 'ripeness'))],
                 'regions': [a == set(y) for a, y in zip(regions.predict(x), column(part, 'regions'))],
                 'regions_rule': [regions_by_rule(p['description']) == set(p['regions']) for p in part]}
        right = {k: [bool(v) for v in flags] for k, flags in right.items()}
        right['card'] = [all(r) for r in zip(right['crop'], right['ripeness'], right['regions'])]
        right['card_rule'] = [all(r) for r in zip(right['crop'], right['ripeness'], right['regions_rule'])]
        result['parts'][name] = {'codes': column(part, 'code'), 'answers': answers, 'seconds': seconds, 'right': right,
                                 'frequent': column(part, 'crop').count(frequent) / len(part)}
        print(name, len(part), {k: round(float(np.mean(v)), 4) for k, v in right.items()}, flush=True)
    with open('results/baseline.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print({k: v for k, v in result.items() if k != 'parts'})


if __name__ == '__main__':
    main()
