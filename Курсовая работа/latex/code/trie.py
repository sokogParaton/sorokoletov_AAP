"""Префиксное дерево над последовательностями номеров токенов.

TokenTrie удобно пополнять: у каждого узла свой словарь «токен -> узел».
CompactTrie хранит готовое дерево в массивах и занимает меньше памяти.
Методы allowed и step у обоих классов одинаковые.
"""
from array import array
from bisect import bisect_left

ROOT = 0


class TokenTrie:
    def __init__(self):
        self.children = [{}]  # узел -> {токен: дочерний узел}
        self.value = {}       # конечный узел -> строка

    def __len__(self):
        return len(self.children)

    def insert(self, tokens, value):
        node = ROOT
        for token in tokens:
            if token not in self.children[node]:
                self.children[node][token] = len(self.children)
                self.children.append({})
            node = self.children[node][token]
        if self.value.setdefault(node, value) != value:
            raise ValueError(f'{value!r} и {self.value[node]!r} '
                             'дают одни и те же токены')

    def allowed(self, node):
        """Токены, которыми можно продолжить префикс, ведущий в этот узел."""
        return list(self.children[node])

    def step(self, node, token):
        return self.children[node][token]

    def find(self, tokens):
        """Узел, в который ведет префикс, или None, если такого пути нет."""
        node = ROOT
        for token in tokens:
            node = self.children[node].get(token)
            if node is None:
                return None
        return node


class CompactTrie:
    """Узлы перенумерованы обходом в ширину, поэтому дети узла v
    занимают подряд идущие номера first[v], ..., first[v + 1] - 1."""

    def __init__(self, trie):
        order, token, first = [ROOT], [-1], []
        for old in order:  # список растет по ходу обхода
            first.append(len(order))
            for t in sorted(trie.children[old]):
                order.append(trie.children[old][t])
                token.append(t)
        first.append(len(order))
        self.token = array('i', token)  # токен на ребре в узел
        self.first = array('i', first)
        self.value = {new: trie.value[old]
                      for new, old in enumerate(order)
                      if old in trie.value}

    def __len__(self):
        return len(self.token)

    def allowed(self, node):
        return self.token[self.first[node]:self.first[node + 1]]

    def step(self, node, token):
        left, right = self.first[node], self.first[node + 1]
        child = bisect_left(self.token, token, left, right)      # двоичный поиск среди детей
        if child == right or self.token[child] != token:
            raise KeyError(token)
        return child
