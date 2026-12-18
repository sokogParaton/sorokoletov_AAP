"""Схемы для текста работы: рисует figures/scheme_*.png.

Координаты в сантиметрах, ширина каждого рисунка 16 см, поэтому при вставке
в текст без масштабирования кегль подписей совпадает с заданным.
Перед сохранением проверяется, что подписи ни на что не наезжают.
"""
import os
import re
from itertools import count
from math import cos, pi, sin

os.environ['HF_HUB_OFFLINE'] = '1'          # токенизатор берем из кэша, в сеть не ходим
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle

from cards import REGIONS, RIPENESS, load_crops

# в Times New Roman нет знаков ␣ и ↵, их рисует второй шрифт списка
plt.rcParams['font.family'] = ['Times New Roman', 'DejaVu Sans']
WIDTH, DPI, SIZE, LINE = 16, 300, 10.5, 0.9
GRAY = '0.9'
EXAMPLES = ['Лук порей', 'Лук репчатый', 'Лук шалот', 'Томат', 'Тмин', 'Тмин овощной']


def number(n):
    """25798 -> 25 798 (с неразрывным пробелом)."""
    return f'{n:,}'.replace(',', ' ')


class Block:
    """Фигура блок-схемы с центром (x, y)."""

    def __init__(self, x, y, w, h, kind):
        self.x, self.y, self.w, self.h, self.kind = x, y, w, h, kind
        slant = 0.2 if kind == 'io' else 0           # середина наклонной стороны
        self.top, self.bottom = (x, y + h / 2), (x, y - h / 2)
        self.left, self.right = (x - w / 2 + slant, y), (x + w / 2 - slant, y)

    def holds(self, x0, y0, x1, y1):
        """Помещается ли прямоугольник подписи внутрь фигуры."""
        dx = max(abs(x0 - self.x), abs(x1 - self.x)) / (self.w / 2)
        dy = max(abs(y0 - self.y), abs(y1 - self.y)) / (self.h / 2)
        if self.kind == 'if':
            return dx + dy <= 1
        if self.kind == 'circle':
            return dx ** 2 + dy ** 2 <= 1
        margin = {'io': 0.4, 'call': 0.25}.get(self.kind, 0.08)
        return dx * self.w / 2 <= self.w / 2 - margin and dy <= 0.97


class Scheme:
    def __init__(self, name, height, base=0.0):
        self.name, self.height, self.base = name, height, base      # base это нижний край
        self.fig = plt.figure(figsize=(WIDTH / 2.54, (height - base) / 2.54), dpi=DPI)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, WIDTH), ylim=(base, height))
        self.ax.axis('off')
        self.texts, self.lines, self.blocks = [], [], []

    def text(self, x, y, s, ha='center', inside=None):
        """Подпись с серединой на высоте y. Строки ставятся по одной, чтобы шаг был ровным."""
        lines = s.split('\n')
        for i, line in enumerate(lines):
            base = y + ((len(lines) - 1) / 2 - i) * 0.43 - 0.12
            t = self.ax.text(x, base, line, ha=ha, va='baseline', fontsize=SIZE, zorder=5)
            self.texts.append((t, inside))

    def block(self, x, y, w, h, s, kind='process', fill='white', double=False):
        b = Block(x, y, w, h, kind)
        style = dict(facecolor=fill, edgecolor='black', linewidth=LINE, zorder=3)
        x0, x1, y0, y1 = x - w / 2, x + w / 2, y - h / 2, y + h / 2
        if kind == 'if':
            shape = Polygon([b.top, b.right, b.bottom, b.left], **style)
        elif kind == 'io':
            shape = Polygon([(x0 + 0.4, y1), (x1, y1), (x1 - 0.4, y0), (x0, y0)], **style)
        elif kind == 'circle':
            shape = Circle((x, y), w / 2, **style)
        elif kind == 'end':
            r = h / 2
            turn = [pi * k / 60 for k in range(61)]
            shape = Polygon([(x1 - r + r * sin(a), y + r * cos(a)) for a in turn]
                            + [(x0 + r - r * sin(a), y - r * cos(a)) for a in turn], **style)
        else:
            shape = Rectangle((x0, y0), w, h, **style)
        self.ax.add_patch(shape)
        if kind == 'call':
            for side in (x0 + 0.18, x1 - 0.18):
                self.ax.plot([side, side], [y0, y1], color='black', lw=LINE, zorder=4)
        if double:
            self.ax.add_patch(Circle((x, y), w / 2 - 0.07, fill=False, linewidth=LINE, zorder=4))
        self.blocks.append(b)
        if s:
            self.text(x, y, s, inside=b)
        return b

    def line(self, *points, arrow=True):
        """Ломаная по точкам, в конце стрелка."""
        for a, b in zip(points, points[1:]):
            self.lines.append((a, b))
        end = points[-1]
        if arrow:
            (x0, y0), (x1, y1) = points[-2:]
            length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            ux, uy = (x1 - x0) / length, (y1 - y0) / length
            bx, by = x1 - 0.26 * ux, y1 - 0.26 * uy
            self.ax.add_patch(Polygon([(x1, y1), (bx - 0.085 * uy, by + 0.085 * ux),
                                       (bx + 0.085 * uy, by - 0.085 * ux)], color='black', lw=0, zorder=4))
            end = (bx, by)
        xs, ys = zip(*points[:-1], end)
        self.ax.plot(xs, ys, color='black', lw=LINE, zorder=2, solid_capstyle='butt', solid_joinstyle='miter')

    def check(self):
        """Подписи внутри своих фигур, не задевают линии, друг друга и край рисунка."""
        self.fig.canvas.draw()
        to_cm = self.ax.transData.inverted()
        boxes, problems = [], []
        for t, inside in self.texts:
            (x0, y0), (x1, y1) = to_cm.transform(t.get_window_extent())
            name = t.get_text()
            if inside is not None and not inside.holds(x0, y0, x1, y1):
                problems.append(f'не помещается: {name} ({x1 - x0:.2f} x {y1 - y0:.2f})')
            if x0 < 0.05 or y0 < self.base + 0.05 or x1 > WIDTH - 0.05 or y1 > self.height - 0.05:
                problems.append(f'за краем: {name}')
            for other, (a0, b0, a1, b1) in boxes:
                if x0 < a1 and a0 < x1 and y0 < b1 and b0 < y1:
                    problems.append(f'наезжают: {name} / {other}')
            for b in self.blocks:
                if b is not inside and x0 < b.x + b.w / 2 and x1 > b.x - b.w / 2 \
                        and y0 < b.y + b.h / 2 and y1 > b.y - b.h / 2 and b.kind not in ('if', 'circle'):
                    problems.append(f'на чужом блоке: {name}')
            for (ax, ay), (bx, by) in self.lines:
                for k in range(201):
                    px, py = ax + (bx - ax) * k / 200, ay + (by - ay) * k / 200
                    if x0 - 0.03 < px < x1 + 0.03 and y0 < py < y1:
                        problems.append(f'линия через текст: {name}')
                        break
            boxes.append((name, (x0, y0, x1, y1)))
        return problems

    def save(self):
        for p in self.check():
            print(self.name, p)
        os.makedirs('figures', exist_ok=True)
        self.fig.savefig(f'figures/{self.name}.png', dpi=DPI, facecolor='white')
        plt.close(self.fig)


def draw_trie():
    from transformers import AutoTokenizer

    from constraints import Choice
    from lm import BASE
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    trie = Choice(EXAMPLES, lambda s: tokenizer.encode(s, add_special_tokens=False)).trie

    def show(token):
        return tokenizer.decode([token]).replace(' ', '␣').replace('\n', '↵')

    labels = ['—'] + [show(t) for t in trie.token[1:]]
    first = trie.first.tolist()
    print('строк нет в реестре:', sorted(set(EXAMPLES) - set(load_crops())))
    print('номера токенов:', trie.token.tolist())
    print('token:', labels)
    print('first:', first)
    print('концы строк:', trie.value)

    s = Scheme('scheme_trie', 12.5)
    x, y = {}, {}
    leaves = count()

    def place(node, depth):
        children = range(first[node], first[node + 1])
        y[node] = 12.05 - 1.4 * depth
        for c in children:
            place(c, depth + 1)
        if children:
            x[node] = sum(x[c] for c in children) / len(children)
        else:
            x[node] = 1.4 + 2.6 * next(leaves)

    place(0, 0)
    r = 0.36
    for node in range(len(trie)):
        s.block(x[node], y[node], 2 * r, 2 * r, str(node), 'circle', double=node in trie.value)
        if node in trie.value:
            s.text(x[node], y[node] - r - 0.3, f'«{trie.value[node]}»')
        for c in range(first[node], first[node + 1]):
            dx, dy = x[c] - x[node], y[c] - y[node]
            d = (dx * dx + dy * dy) ** 0.5
            s.line((x[node] + r * dx / d, y[node] + r * dy / d), (x[c] - r * dx / d, y[c] - r * dy / d))
            # подпись сбоку от ребра, с внешней стороны
            k = 0.5 if abs(dx) < 3 else 0.6
            outer = -1 if dx < 0 else 1
            px, py = x[node] + k * dx, y[node] + k * dy
            if abs(dx) < 0.01:
                s.text(px + 0.12, py, labels[c], ha='left')
            else:
                shift = 0.12 + 0.2 * abs(dx / dy)
                s.text(px + outer * shift, py + 0.05, labels[c], ha='right' if outer < 0 else 'left')

    # таблица массивов в две полосы, в first на один элемент больше, чем узлов
    half = (len(first) + 1) // 2
    left, head, cell, row = 0.25, 1.5, 1.27, 0.55
    for part, top in ((range(half), 3.7), (range(half, len(first)), 1.75)):
        s.ax.add_patch(Rectangle((left, top - row), head + len(part) * cell, row, facecolor=GRAY, lw=0, zorder=1))
        rows = [['узел v'] + [str(v) for v in part],
                ['token[v]'] + [labels[v] if v < len(labels) else '' for v in part],
                ['first[v]'] + [str(first[v]) for v in part]]
        for i, values in enumerate(rows):
            for j, value in enumerate(values):
                cx = left + head / 2 if j == 0 else left + head + (j - 0.5) * cell
                if value:
                    s.text(cx, top - (i + 0.5) * row, value)
        right = left + head + len(part) * cell
        for i in range(4):
            s.line((left, top - i * row), (right, top - i * row), arrow=False)
        for j in range(len(part) + 2):
            cx = left if j == 0 else left + head + (j - 1) * cell
            s.line((cx, top), (cx, top - 3 * row), arrow=False)
    s.save()


def draw_method():
    s = Scheme('scheme_method', 8.3)
    lx, rx, w = 4.6, 11.4, 5.2
    text = s.block(lx, 7.75, w, 0.9, 'Описание сорта', 'io')
    book = s.block(rx, 7.75, w, 0.9, 'Справочник', 'io')
    model = s.block(lx, 6.2, w, 1.1, 'Языковая модель', fill=GRAY)
    tree = s.block(rx, 6.2, w, 1.1, 'Префиксное дерево,\nтекущий узел', fill=GRAY)
    probs = s.block(lx, 4.6, w, 1.1, 'Вероятности всех\nтокенов словаря')
    allowed = s.block(rx, 4.6, w, 1.1, 'Разрешенные токены')
    pick = s.block(8, 2.8, 9.6, 1.1, 'Выбор среди разрешенных:\nсамый вероятный токен')
    card = s.block(8, 0.6, 5.2, 0.9, 'Готовая карточка', 'io')
    for a, b in ((text, model), (book, tree), (model, probs), (tree, allowed)):
        s.line(a.bottom, b.top)
    s.line(probs.bottom, (lx, pick.top[1]))
    s.line(allowed.bottom, (rx, pick.top[1]))
    s.line(pick.left, (0.7, pick.y), (0.7, model.y), model.left)
    s.line(pick.right, (15.3, pick.y), (15.3, tree.y), tree.right)
    s.text(1.9, pick.y - 0.55, 'дописать\nтокен в текст')
    s.text(14.1, pick.y - 0.55, 'перейти\nв новый узел')
    s.line(pick.bottom, card.top)
    s.text(8.2, 1.68, 'после конца последней строки', ha='left')
    s.save()


def draw_greedy():
    s = Scheme('scheme_greedy', 19.4)
    x, w = 5.7, 6.0
    begin = s.block(x, 18.9, 2.8, 0.8, 'Начало', 'end')
    data = s.block(x, 17.5, w + 0.6, 1.1, 'Прочитанное описание,\nограничение', 'io')
    start = s.block(x, 15.85, w, 1.15, 'Пройти вынужденные\nтокены от начала', 'call')
    init = s.block(x, 14.25, w, 1.05, 'Записать их в ответ\nи в непрочитанные')
    done = s.block(x, 12.0, 5.8, 2.0, 'Строка\nзакончена?', 'if')
    out = s.block(13.2, 12.0, 3.6, 1.0, 'Токены ответа', 'io')
    end = s.block(13.2, 10.3, 2.4, 0.8, 'Конец', 'end')
    unread = s.block(x, 9.4, 6.8, 2.0, 'Есть непрочитанные\nтокены?', 'if')
    read = s.block(x, 7.35, 5.0, 1.1, 'Модель читает их и дает\nвероятности')
    last = s.block(11.2, 7.35, 4.8, 1.1, 'Взять последние\nвероятности модели')
    pick = s.block(x, 5.3, w, 1.1, 'Из разрешенных токенов\nвзять самый вероятный')
    step = s.block(x, 3.65, w, 1.15, 'Перейти по нему и пройти\nвынужденные токены', 'call')
    add = s.block(x, 1.75, w, 1.5, 'Выбранный и вынужденные\nтокены дописать в ответ,\nсчитать их непрочитанными')
    for a, b in ((begin, data), (data, start), (start, init), (init, done), (done, unread),
                 (unread, read), (read, pick), (pick, step), (step, add), (out, end)):
        s.line(a.bottom, b.top)
    s.line(done.right, out.left)
    s.line(unread.right, (last.x, unread.y), last.top)
    s.line(last.bottom, (last.x, 6.35), (x, 6.35))
    s.line(add.bottom, (x, 0.5), (0.8, 0.5), (0.8, 13.35), (x, 13.35))
    s.text(done.right[0] + 0.2, done.y + 0.25, 'да', ha='left')
    s.text(x + 0.15, 10.7, 'нет', ha='left')
    s.text(unread.right[0] + 0.2, unread.y + 0.25, 'нет', ha='left')
    s.text(x + 0.15, 8.16, 'да', ha='left')
    s.save()


def draw_best_first():
    s = Scheme('scheme_best_first', 12.75, base=-0.15)
    lx, x, w, rail, joint = 2.35, 7.9, 6.8, 15.8, 12.35
    begin = s.block(lx, 12.2, 2.8, 0.8, 'Начало', 'end')
    data = s.block(lx, 10.8, 4.5, 1.45, 'Прочитанное\nописание,\nограничение', 'io')
    init = s.block(lx, 8.85, 4.5, 1.9, 'Пройти вынужденные\nтокены, положить\nначало в кучу\nс ценой 0', 'call')
    empty = s.block(x, 11.25, 5.0, 1.5, 'Куча пуста?', 'if')
    end = s.block(13.3, 11.25, 2.2, 0.8, 'Конец', 'end')
    pop = s.block(x, 9.45, 5.4, 1.05, 'Снять с кучи вариант\nс наименьшей ценой')
    ready = s.block(x, 7.55, 6.8, 2.0, 'Строка закончена\nи цена полная?', 'if')
    out = s.block(13.75, 7.55, 3.4, 1.5, 'Выдать строку\nи логарифм ее\nвероятности', 'io')
    lazy = s.block(x, 5.5, w, 1.05, 'Модель читает вариант,\nв цене учтены все его токены')
    done = s.block(x, 3.85, 6.0, 1.5, 'Строка\nзакончена?', 'if')
    back = s.block(1.8, 3.85, 3.3, 1.05, 'Вернуть в кучу\nс полной ценой')
    grow = s.block(x, 2.05, w, 1.05, 'По каждому разрешенному токену\nсделать шаг, пройти вынужденные', 'call')
    push = s.block(x, 0.65, w, 1.05, 'Положить продолжения в кучу,\nв цене учтен выбранный токен')
    for a, b in ((begin, data), (data, init), (empty, pop), (pop, ready),
                 (ready, lazy), (lazy, done), (done, grow), (grow, push)):
        s.line(a.bottom, b.top)
    s.line(init.right, (4.95, init.y), (4.95, joint), (x, joint), empty.top)
    s.line(empty.right, end.left)
    s.line(ready.right, out.left)
    s.line(done.left, back.right)
    s.line(push.bottom, (x, -0.05), (rail, -0.05), (rail, joint), (x, joint))
    s.line(out.right, (rail, out.y))
    s.line(back.bottom, (back.x, -0.05), (x, -0.05))
    s.text(empty.right[0] + 0.2, empty.y + 0.25, 'да', ha='left')
    s.text(x + 0.15, 10.24, 'нет', ha='left')
    s.text(ready.right[0] + 0.05, ready.y + 0.25, 'да', ha='left')
    s.text(x + 0.15, 6.29, 'нет', ha='left')
    s.text(done.left[0] - 0.2, done.y + 0.25, 'да', ha='right')
    s.text(x + 0.15, 2.84, 'нет', ha='left')
    s.save()


def count_lines(path):
    with open(path, encoding='utf-8') as f:
        return sum(1 for _ in f)


def draw_data():
    with open('results/dataset.log', encoding='utf-8') as f:
        log = f.read()
    size = {name: (int(n), int(crops)) for name, n, crops in
            re.findall(r'^(\w+): (\d+) описаний, (\d+) культур', log, re.M)}
    short = int(re.search(r"короткое или пустое описание': (\d+)", log).group(1))
    total = sum(n for n, _ in size.values())
    varieties = count_lines('data/registry.csv') - 1
    chosen, pages = count_lines('data/pages_to_fetch.csv') - 1, count_lines('data/pages.jsonl')
    assert pages - short == total, 'числа в dataset.log и pages.jsonl не сходятся'

    s = Scheme('scheme_data', 16.2, base=0.3)
    lx, mx, rx, w = 2.6, 8.0, 13.4, 4.5
    pdf = s.block(lx, 15.5, w, 1.0, 'PDF реестра', 'io')
    site = s.block(rx, 15.5, w, 1.0, 'Страницы сайта', 'io')
    table = s.block(lx, 13.3, w, 1.5, f'Разбор таблиц:\n{number(varieties)} сортов')
    pick = s.block(mx, 13.3, w, 1.5, f'Отбор сортов\nпо годам:\n{number(chosen)} адресов')
    load = s.block(rx, 13.3, w, 1.5, f'Загрузка и разбор:\n{number(pages)} страниц')
    join = s.block(mx, 10.9, 15.3, 1.1, f'Объединение по коду сорта, без {short} пустых и коротких описаний')
    cards = s.block(mx, 9.1, 8.6, 1.1, f'Описания с готовыми карточками: {number(total)}')
    split = s.block(mx, 7.4, 8.6, 1.0, 'Деление по году включения в реестр')
    xs, bw = [2.05, 6.02, 9.98, 13.95], 3.6
    old = s.block((xs[0] + xs[1]) / 2, 4.4, 7.57, 1.1, f"Отложить {size['new_crops'][1]} культур целиком")
    boxes = []
    for x, title, key in zip(xs, ('Новые культуры', 'Обучающая', 'Настроечная', 'Проверочная'),
                             ('new_crops', 'train', 'dev', 'test')):
        n, crops = size[key]
        word = 'описание' if n % 10 == 1 and n % 100 != 11 else 'описания' if n % 10 in (2, 3, 4) \
            and n % 100 not in (12, 13, 14) else 'описаний'
        kinds = 'культуры' if crops % 10 in (2, 3, 4) and crops % 100 not in (12, 13, 14) else 'культур'
        boxes.append(s.block(x, 1.35, bw, 1.7, f'{title}\n{number(n)} {word}\n{crops} {kinds}', fill=GRAY))
    s.line(pdf.bottom, table.top)
    s.line(site.bottom, load.top)
    s.line(table.right, pick.left)
    s.line(pick.right, load.left)
    s.line(table.bottom, (lx, join.top[1]))
    s.line(load.bottom, (rx, join.top[1]))
    s.line(join.bottom, cards.top)
    s.line(cards.bottom, split.top)
    bus = 6.35
    s.line(split.bottom, (mx, bus), arrow=False)
    s.line((mx, bus), (old.x, bus), old.top)
    s.line((mx, bus), (xs[2], bus), boxes[2].top)
    s.line((xs[2], bus), (xs[3], bus), boxes[3].top)
    s.line((xs[0], old.bottom[1]), boxes[0].top)
    s.line((xs[1], old.bottom[1]), boxes[1].top)
    s.text(old.x + 0.15, 5.75, 'до 2021 включительно', ha='left')
    s.text(xs[2] + 0.15, 5.75, '2022', ha='left')
    s.text(xs[3] - 0.15, 5.75, '2023–2024', ha='right')
    s.text(xs[0] + 0.15, 3.1, f"эти {size['new_crops'][1]}", ha='left')
    s.text(xs[1] + 0.15, 3.1, 'остальные', ha='left')
    s.save()


def draw_card():
    crops = len(load_crops())
    s = Scheme('scheme_card', 9.75)
    lx, rx, lw, rw = 2.7, 9.2, 4.4, 4.8
    ys = [9.15, 7.2, 5.25]
    words = [s.block(lx, y, lw, 1.1, t, fill=GRAY)
             for y, t in zip(ys, ('«Культура:»', '«Срок созревания:»', '«Регионы:»'))]
    crop = s.block(rx, ys[0], rw, 1.1, 'Справочник культур')
    ripe = s.block(rx, ys[1], rw, 1.1, 'Справочник сроков')
    root = s.block(rx, ys[2], rw, 1.1, 'Корень дерева\nрегионов')
    name = s.block(rx, 3.3, rw, 1.1, 'Название региона,\nтокен за токеном')
    end = s.block(rx, 1.6, rw, 0.9, 'Карточка закончена', 'end')
    for a, b in zip(words, (crop, ripe, root)):
        s.line(a.right, b.left)
    for a, b in ((crop, words[1]), (ripe, words[2])):
        mid = a.bottom[1] - 0.48
        s.line(a.bottom, (rx, mid), (lx, mid), b.top)
        s.text(rx - 0.2, mid + 0.24, 'конец строки ↵', ha='right')
    s.text(12.0, ys[0], f'одна из {crops} строки', ha='left')
    s.text(12.0, ys[1], f'одна из {len(RIPENESS)} строк', ha='left')
    s.text(12.0, ys[2] + 0.3, f'{len(REGIONS)} регионов и зон', ha='left')
    s.line(root.bottom, name.top)
    rail = 12.1
    s.line(name.right, (rail, name.y), (rail, root.y - 0.25), (root.right[0], root.y - 0.25))
    s.text(rail + 0.15, 4.1, 'запятая: вернуться\nв корень дерева,\nвыбранный регион\nбольше не предлагать', ha='left')
    s.line(name.bottom, end.top)
    s.text(rx + 0.2, 2.42, 'конец строки ↵', ha='left')
    s.block(0.95, 0.4, 0.9, 0.5, '', fill=GRAY)
    s.text(1.6, 0.4, 'постоянный текст', ha='left')
    s.block(6.2, 0.4, 0.9, 0.5, '')
    s.text(6.85, 0.4, 'токен выбирается по дереву справочника', ha='left')
    s.save()


if __name__ == '__main__':
    draw_trie()
    draw_method()
    draw_greedy()
    draw_best_first()
    draw_data()
    draw_card()
