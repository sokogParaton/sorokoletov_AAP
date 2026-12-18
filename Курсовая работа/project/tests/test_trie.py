import random

import pytest

from trie import CompactTrie, TokenTrie


def random_sequences(rnd, count, alphabet=6, longest=7):
    return {tuple(rnd.randrange(alphabet) for _ in range(rnd.randint(1, longest))) for _ in range(count)}


def build(sequences):
    trie = TokenTrie()
    for s in sequences:
        trie.insert(s, s)
    return trie


@pytest.mark.parametrize('seed', range(50))
def test_allowed_matches_definition(seed):
    """Разрешенные токены совпадают с найденными полным просмотром множества."""
    rnd = random.Random(seed)
    sequences = random_sequences(rnd, 60)
    trie = build(sequences)
    compact = CompactTrie(trie)
    prefixes = {s[:i] for s in sequences for i in range(len(s) + 1)}
    for prefix in prefixes:
        expected = {s[len(prefix)] for s in sequences if len(s) > len(prefix) and s[:len(prefix)] == prefix}
        assert set(trie.allowed(trie.find(prefix))) == expected
        node = 0
        for token in prefix:
            node = compact.step(node, token)
        assert list(compact.allowed(node)) == sorted(expected)
        assert compact.value.get(node) == (prefix if prefix in sequences else None)


def test_number_of_nodes():
    """Узлов ровно столько, сколько различных префиксов, включая пустой."""
    sequences = random_sequences(random.Random(1), 200)
    prefixes = {s[:i] for s in sequences for i in range(len(s) + 1)}
    assert len(build(sequences)) == len(CompactTrie(build(sequences))) == len(prefixes)


def test_foreign_prefix():
    trie = build([(1, 2, 3), (1, 5)])
    assert trie.find((2,)) is None
    with pytest.raises(KeyError):
        CompactTrie(trie).step(0, 7)


def test_same_tokens_for_different_strings():
    trie = TokenTrie()
    trie.insert((1, 2), 'а')
    with pytest.raises(ValueError):
        trie.insert((1, 2), 'б')
