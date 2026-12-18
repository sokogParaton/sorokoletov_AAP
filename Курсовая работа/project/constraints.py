"""Ограничения на текст, построенные из префиксных деревьев.

Каждое ограничение работает как автомат: есть начальное состояние start,
allowed(state) дает разрешенные токены, step(state, token) дает новое
состояние, finished(state) сообщает, что текст закончен. Состояния
неизменяемые, поэтому поиск может держать сразу несколько вариантов.
"""
from trie import CompactTrie, TokenTrie


class Literal:
    """Постоянный текст, выбора у модели нет."""

    def __init__(self, text, encode):
        self.tokens = encode(text)
        self.start = 0

    def allowed(self, state):
        return [self.tokens[state]]

    def step(self, state, token):
        if token != self.tokens[state]:
            raise KeyError(token)
        return state + 1

    def finished(self, state):
        return state == len(self.tokens)


class Choice:
    """Ровно одна строка из справочника. Строка заканчивается знаком end."""

    def __init__(self, strings, encode, end='\n'):
        trie = TokenTrie()
        for s in strings:
            trie.insert(encode(f' {s}{end}'), s)
        if any(trie.children[node] for node in trie.value):
            raise ValueError('одна строка справочника продолжает другую')
        self.trie = CompactTrie(trie)
        self.start = 0

    def allowed(self, state):
        return self.trie.allowed(state)

    def step(self, state, token):
        return self.trie.step(state, token)

    def finished(self, state):
        return state in self.trie.value


class UniqueList:
    """Несколько строк справочника через запятую, без повторов.

    Каждая строка входит в дерево дважды: с запятой, если список
    продолжается, и с концом строки, если она последняя. Для узла хранятся
    битовые маски more и last: какие строки лежат в его поддереве.
    Состояние: узел и маска уже выбранных строк.
    """

    def __init__(self, strings, encode, end='\n'):
        trie = TokenTrie()
        for i, s in enumerate(strings):
            trie.insert(encode(f' {s},'), (i, False))
            trie.insert(encode(f' {s}{end}'), (i, True))
        self.trie = CompactTrie(trie)
        self.full = (1 << len(strings)) - 1
        self.start = (0, 0)
        self.more, self.last = [0] * len(self.trie), [0] * len(self.trie)
        for node in range(len(self.trie) - 1, -1, -1):
            if node in self.trie.value:
                i, is_last = self.trie.value[node]
                (self.last if is_last else self.more)[node] = 1 << i
            for child in range(self.trie.first[node], self.trie.first[node + 1]):
                self.more[node] |= self.more[child]
                self.last[node] |= self.last[child]

    def allowed(self, state):
        node, used = state
        free = self.full & ~used
        several = free & (free - 1) != 0        # свободных строк больше одной
        children = range(self.trie.first[node], self.trie.first[node + 1])
        return [self.trie.token[c] for c in children
                if self.last[c] & free or several and self.more[c] & free]

    def step(self, state, token):
        node, used = state
        node = self.trie.step(node, token)
        if node in self.trie.value:
            i, is_last = self.trie.value[node]
            used |= 1 << i
            if not is_last:
                node = 0
        return node, used

    def finished(self, state):
        return state[0] in self.trie.value


class Template:
    """Несколько ограничений подряд. Состояние: номер части и состояние внутри нее."""

    def __init__(self, *parts):
        self.parts = parts
        self.start = (0, parts[0].start)

    def allowed(self, state):
        i, inner = state
        return self.parts[i].allowed(inner)

    def step(self, state, token):
        i, inner = state
        inner = self.parts[i].step(inner, token)
        if self.parts[i].finished(inner) and i + 1 < len(self.parts):
            return i + 1, self.parts[i + 1].start
        return i, inner

    def finished(self, state):
        i, inner = state
        return i == len(self.parts) - 1 and self.parts[i].finished(inner)
