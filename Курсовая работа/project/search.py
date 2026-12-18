"""Генерация под ограничением: жадный, лучевой и точный поиск, полный перебор.

Ограничением может быть любой автомат из constraints.py, контекстом служит Context из lm.py.
"""
from itertools import count

import torch


def forced(constraint, state):
    """Проходит шаги, где разрешен один токен: модель не нужна."""
    chain = []
    while not constraint.finished(state):
        allowed = constraint.allowed(state)
        if len(allowed) > 1:
            break
        chain.append(allowed[0])
        state = constraint.step(state, chain[-1])
    return chain, state


def scores(logp, allowed):
    """Логарифмы вероятностей только для разрешенных токенов."""
    return logp[torch.tensor(allowed, device=logp.device)].tolist()


def greedy(context, constraint):
    """На каждой развилке берет самый вероятный из разрешенных токенов."""
    unread, state = forced(constraint, constraint.start)
    tokens = list(unread)
    while not constraint.finished(state):
        logp = context.extend(unread) if unread else context.last
        allowed = constraint.allowed(state)
        values = scores(logp, allowed)
        token = allowed[values.index(max(values))]
        chain, state = forced(constraint, constraint.step(state, token))
        unread = [token] + chain
        tokens += unread
    return tokens


def beam(context, constraint, width):
    """Держит width лучших префиксов. Возвращает строку и логарифм ее вероятности."""
    beams, done = [(0.0, [], constraint.start)], []
    while beams:
        if beams[0][1]:
            rows = context.peek_batch([tokens for _, tokens, _ in beams])[:, -1]
        else:
            rows = [context.last]
        options = []
        for (score, tokens, state), logp in zip(beams, rows):
            allowed = constraint.allowed(state)
            for token, value in zip(allowed, scores(logp, allowed)):
                options.append((score + value, tokens + [token], constraint.step(state, token)))
        options.sort(key=lambda o: -o[0])
        beams = []
        for option in options[:width]:
            (done if constraint.finished(option[2]) else beams).append(option)
        if done and beams and max(done)[0] >= beams[0][0]:
            break
    score, tokens, _ = max(done)
    return tokens, score


class Heap:
    """Двоичная куча: в корне, items[0], всегда наименьший элемент."""

    def __init__(self):
        self.items = []

    def push(self, item):
        """Новый элемент поднимается, пока он меньше родителя."""
        items, i = self.items, len(self.items)
        items.append(item)
        while i and items[i] < items[(i - 1) // 2]:
            parent = (i - 1) // 2
            items[i], items[parent] = items[parent], items[i]
            i = parent

    def pop(self):
        """Последний элемент встает в корень и опускается, меняясь с меньшим из детей."""
        items, i = self.items, 0
        items[0], items[-1] = items[-1], items[0]
        smallest = items.pop()
        while 2 * i + 1 < len(items):
            child = 2 * i + 1
            if child + 1 < len(items) and items[child + 1] < items[child]:
                child += 1
            if items[i] < items[child]:
                break
            items[i], items[child] = items[child], items[i]
            i = child
        return smallest


def best_first(context, constraint):
    """Выдает строки по убыванию вероятности, начиная с лучшей.

    Вероятность начала не меньше вероятности продолжения, поэтому
    первая законченная строка с вершины кучи и есть лучшая.
    """
    order = count()  # чтобы куча не сравнивала состояния
    chain, state = forced(constraint, constraint.start)
    heap = Heap()
    heap.push((0.0, next(order), chain, state, 0))
    while heap.items:
        cost, _, tokens, state, known = heap.pop()
        if known == len(tokens) and constraint.finished(state):
            yield tokens, -cost
            continue
        rows = context.last[None]
        if tokens:
            rows = torch.cat([rows, context.peek(tokens)])
        if known < len(tokens):
            where = torch.arange(known, len(tokens),
                                 device=rows.device)
            what = torch.tensor(tokens[known:], device=rows.device)
            cost -= rows[where, what].sum().item()
        if constraint.finished(state):
            item = (cost, next(order), tokens, state, len(tokens))
            heap.push(item)
            continue
        allowed = constraint.allowed(state)
        for token, value in zip(allowed, scores(rows[-1], allowed)):
            step = constraint.step(state, token)
            chain, child = forced(constraint, step)
            longer = tokens + [token] + chain
            item = (cost - value, next(order), longer, child,
                    len(tokens) + 1)
            heap.push(item)


def exhaustive(context, sequences, batch=64):
    """Логарифм вероятности каждой последовательности токенов, полный перебор."""
    result = []
    for i in range(0, len(sequences), batch):
        part = sequences[i:i + batch]
        longest = max(map(len, part))
        padded = [s + [0] * (longest - len(s)) for s in part]
        rows = context.peek_batch(padded)
        first = context.last.expand(len(part), 1, -1)
        rows = torch.cat([first, rows[:, :-1]], dim=1)
        values = rows.gather(2, torch.tensor(padded, device=rows.device)[..., None])[..., 0]
        mask = torch.tensor([[1.0] * len(s) + [0.0] * (longest - len(s)) for s in part], device=rows.device)
        result += (values * mask).sum(dim=1).tolist()
    return result


def free(context, stop, limit=40, temperature=0.0, generator=None):
    """Обычная генерация без ограничений до одного из токенов stop."""
    tokens, logp = [], context.last
    while len(tokens) < limit:
        if temperature:
            p = torch.softmax(logp / temperature, dim=-1).cpu()
            token = int(torch.multinomial(p, 1, generator=generator))
        else:
            token = int(logp.argmax())
        tokens.append(token)
        if token in stop:
            break
        logp = context.extend([token])
    return tokens
