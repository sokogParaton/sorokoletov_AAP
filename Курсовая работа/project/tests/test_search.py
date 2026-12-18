import random

import pytest

import search
from constraints import Choice
from fake import FakeContext, encode

WORDS = ['лук', 'лук порей', 'лук шалот', 'рожь', 'рожь озимая', 'рожь яровая', 'рис', 'редис', 'редька', 'репа']


def brute_force(seed):
    """Вероятность каждой строки считается отдельно, без дерева."""
    result = {}
    for word in WORDS:
        tokens, context, total = encode(f' {word}\n'), FakeContext(seed), 0.0
        for t in tokens:
            total += context.last[t].item()
            context.extend([t])
        result[word] = total
    return result


def text(tokens):
    from fake import ALPHABET
    return ''.join(ALPHABET[t] for t in tokens).strip()


@pytest.mark.parametrize('seed', range(200))
def test_best_first_returns_strings_by_probability(seed):
    expected = sorted(brute_force(seed).items(), key=lambda p: -p[1])
    found = [(text(t), s) for t, s in search.best_first(FakeContext(seed), Choice(WORDS, encode))]
    assert [w for w, _ in found] == [w for w, _ in expected]
    assert [s for _, s in found] == pytest.approx([s for _, s in expected], abs=1e-3)


@pytest.mark.parametrize('seed', range(50))
def test_exhaustive_and_beam(seed):
    expected = brute_force(seed)
    values = search.exhaustive(FakeContext(seed), [encode(f' {w}\n') for w in WORDS], batch=4)
    assert values == pytest.approx([expected[w] for w in WORDS], abs=1e-3)
    tokens, score = search.beam(FakeContext(seed), Choice(WORDS, encode), width=len(WORDS))
    assert text(tokens) == max(expected, key=expected.get)
    assert score == pytest.approx(max(expected.values()), abs=1e-3)


@pytest.mark.parametrize('seed', range(50))
def test_greedy_follows_the_best_allowed_token(seed):
    constraint, context = Choice(WORDS, encode), FakeContext(seed)
    state = constraint.start
    result = search.greedy(FakeContext(seed), constraint)
    for token in result:
        allowed = list(constraint.allowed(state))
        assert token == max(allowed, key=lambda t: context.last[t].item())
        context.extend([token])
        state = constraint.step(state, token)
    assert text(result) in WORDS
