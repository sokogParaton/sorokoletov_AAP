"""Справочники и формат карточки сорта."""
import csv

REGIONS = {
    '*': 'Российская Федерация',
    '1': 'Северный (1)', '2': 'Северо-Западный (2)', '3': 'Центральный (3)',
    '4': 'Волго-Вятский (4)', '5': 'ЦЧО (5)', '6': 'Северо-Кавказский (6)',
    '7': 'Средневолжский (7)', '8': 'Нижневолжский (8)', '9': 'Уральский (9)',
    '10': 'Западно-Сибирский (10)', '11': 'Восточно-Сибирский (11)', '12': 'Дальневосточный (12)',
    'I': 'I световая зона', 'II': 'II световая зона', 'III': 'III световая зона',
    'IV': 'IV световая зона', 'V': 'V световая зона', 'VI': 'VI световая зона', 'VII': 'VII световая зона',
}
RIPENESS = ['не указан', 'очень ранний', 'от очень раннего до раннего', 'ранний (раннеспелый)',
            'среднеранний', 'средний (среднеспелый)', 'среднепоздний', 'поздний (позднеспелый)',
            'от позднего до очень позднего', 'очень поздний', 'ремонтантный']


def load_crops(path='data/registry.csv'):
    with open(path, encoding='utf-8') as f:
        return sorted({row['crop'] for row in csv.DictReader(f)})


def make_card(crop, ripeness, regions):
    return f'Культура: {crop}\nСрок созревания: {ripeness}\nРегионы: {", ".join(regions)}\n'


def read_card(text):
    """Разбирает карточку. Возвращает None, если строки не на своих местах."""
    lines = text.strip().split('\n')
    names = ['Культура: ', 'Срок созревания: ', 'Регионы: ']
    if len(lines) != 3 or not all(line.startswith(name) for line, name in zip(lines, names)):
        return None
    crop, ripeness, regions = (line[len(name):].strip() for line, name in zip(lines, names))
    return {'crop': crop, 'ripeness': ripeness, 'regions': regions.split(', ')}
