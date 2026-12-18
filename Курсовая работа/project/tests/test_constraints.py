import random

import pytest

from constraints import Choice, Literal, Template, UniqueList
from fake import ALPHABET, encode

CROPS = ['лук', 'лук порей', 'лук шалот', 'рожь озимая', 'рожь яровая', 'рис']
ZONES = ['север (1)', 'север (2)', 'юг (3)', 'юг']


def walk(constraint, rnd):
    """Случайный проход по автомату. Пустого списка токенов быть не должно."""
    state, text = constraint.start, ''
    while not constraint.finished(state):
        allowed = list(constraint.allowed(state))
        assert allowed
        token = rnd.choice(allowed)
        text += ALPHABET[token]
        state = constraint.step(state, token)
    return text


def test_choice_gives_only_listed_strings_and_all_of_them():
    rnd, constraint = random.Random(0), Choice(CROPS, encode)
    seen = {walk(constraint, rnd) for _ in range(2000)}
    assert seen == {f' {s}\n' for s in CROPS}


def test_list_has_no_repeats():
    rnd, constraint = random.Random(0), UniqueList(ZONES, encode)
    lengths = set()
    for _ in range(5000):
        text = walk(constraint, rnd)
        items = text.strip().split(', ')
        assert set(items) <= set(ZONES)
        assert len(items) == len(set(items))
        lengths.add(len(items))
    assert lengths == {1, 2, 3, 4}


def test_template():
    rnd = random.Random(0)
    template = Template(Literal('а)', encode), Choice(CROPS, encode), Literal('б)', encode), UniqueList(ZONES, encode))
    for _ in range(1000):
        first, second = walk(template, rnd).strip('\n').split('\n')
        assert first[:3] == 'а) ' and first[3:] in CROPS
        assert second[:3] == 'б) ' and set(second[3:].split(', ')) <= set(ZONES)


def test_foreign_token_is_rejected():
    with pytest.raises(KeyError):
        Choice(CROPS, encode).step(0, encode('я')[0])
