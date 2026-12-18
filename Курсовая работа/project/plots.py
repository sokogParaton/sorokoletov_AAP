"""Графики для текста работы: читает data, model, model2, results и пишет figures/*.png.

Ширина каждого рисунка 15 см, поэтому при вставке в текст без масштабирования
кегль подписей совпадает с заданным. Печать черно-белая: ряды различаются
оттенком серого, штриховкой, маркером и типом линии.
"""
import argparse
import csv
import json
import os
from collections import Counter

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter, NullLocator

WIDTH, DPI = 15, 300
DARK, LIGHT, GRID = '0.35', '0.82', '0.88'        # 0 это черный, 1 белый
plt.rcParams.update({
    'font.family': ['Times New Roman', 'DejaVu Sans'], 'font.size': 12,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True,
    'axes.edgecolor': '0.4', 'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'lines.linewidth': 1.4, 'lines.markersize': 6, 'hatch.linewidth': 0.7})

METHODS = [('free', 'Обычная\nгенерация'), ('retry', 'Повтор'), ('nearest', 'Ближайшая\nстрока'),
           ('greedy', 'Дерево,\nжадный\nпоиск'), ('beam', 'Дерево,\nлучевой\nпоиск'),
           ('best', 'Дерево,\nточный\nпоиск')]


def number(x, position=None):
    """18743 -> 18 743, 0.05 -> 0,05. Второй аргумент передает matplotlib, он не нужен."""
    return f'{x:,.10g}'.replace(',', '\u00a0').replace('.', ',')


def percent(p, position=None, digits=0):
    """0.8 -> 80 %, при digits=1 будет 80,0 %."""
    return f'{100 * p:.{digits}f}\u00a0%'.replace('.', ',')


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def figure(height, xlabel='', ylabel=''):
    """Пустой рисунок с подписями осей и горизонтальной сеткой."""
    fig, ax = plt.subplots(figsize=(WIDTH / 2.54, height / 2.54), layout='constrained')
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis='y')
    return fig, ax


def legend(fig, columns):
    """Подписи рядов ставятся над графиком, чтобы не закрыть данные."""
    fig.legend(loc='outside upper center', ncols=columns, frameon=False,
               handlelength=2.0, handletextpad=0.4, columnspacing=0.9)


def save(fig, name):
    fig.savefig(f'figures/{name}.png', dpi=DPI)
    plt.close(fig)
    print(f'figures/{name}.png готов')


def draw_crops():
    """Пятнадцать культур, у которых в реестре больше всего сортов."""
    with open('data/registry.csv', encoding='utf-8') as f:
        top = Counter(row['crop'] for row in csv.DictReader(f)).most_common(15)
    fig, ax = figure(9, 'Число сортов')
    bars = ax.barh([name for name, _ in top], [n for _, n in top], height=0.65, color=DARK)
    labels = ax.bar_label(bars, labels=[number(n) for _, n in top], padding=3)
    plt.setp(labels, va='center_baseline')        # на одной высоте с названиями культур
    ax.invert_yaxis()                             # самая частая культура сверху
    ax.grid(visible=False)
    ax.margins(x=0.1, y=0.02)
    ax.tick_params(axis='y', length=0)
    ax.xaxis.set_major_formatter(number)
    save(fig, 'crops')


def draw_learning():
    """Ошибка на обучении и на настроечной выборке, шаги второго этапа продолжают первый."""
    logs = [load('model/log.json')]
    if os.path.exists('model2/log.json'):
        logs.append(load('model2/log.json'))
    else:
        print('learning: model2/log.json еще нет, рисую только первый этап')
    fig, ax = figure(8, 'Шаг обучения', 'Ошибка')
    losses, dev, start = [], [], 0
    for log in logs:
        epoch_steps = log['steps'] / log['args']['epochs']
        ax.plot([start + p['step'] for p in log['curve']], [p['loss'] for p in log['curve']],
                color='0.45', label='На обучении' if start == 0 else None)
        losses += [p['loss'] for p in log['curve']] + [e['dev_loss'] for e in log['log']]
        dev += [(start + e['epoch'] * epoch_steps, e['dev_loss']) for e in log['log']]
        start += log['steps']
    ax.plot(*zip(*dev), 'o', color='black', markersize=7, markeredgecolor='white',
            label='На настроечной выборке, конец эпохи')
    marks = [m * 10.0 ** k for k in range(-6, 3) for m in (1, 2, 5)]
    bottom = max(m for m in marks if m <= min(losses))      # ближайшее деление под кривой
    ax.set_yscale('log')
    ax.set_ylim(0.9 * bottom, 1.2 * max(losses))
    ax.set_xlim(left=0)
    ax.yaxis.set_major_locator(FixedLocator(marks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(number)
    ax.xaxis.set_major_formatter(number)
    if len(logs) == 2:
        border = logs[0]['steps']
        ax.axvline(border, color='0.4', linewidth=0.8, zorder=1)
        ax.annotate('начало второго этапа', (border, 1), xycoords=('data', 'axes fraction'),
                    xytext=(5, -4), textcoords='offset points', va='top')
    legend(fig, 2)
    save(fig, 'learning')


def draw_accuracy():
    """Доля верных ответов каждого способа и ее 95-процентный интервал."""
    summary = load('results/summary.json')
    test = summary['crop_test']
    found = [(name, test[m]['right'], LIGHT if m in ('free', 'retry', 'nearest') else DARK)
             for m, name in METHODS if m in test]
    found.append(('TF-IDF\nи SVM', summary['svm']['test']['crop'], LIGHT))
    fig, ax = figure(8.5, ylabel='Верных ответов')
    for i, (_, right, color) in enumerate(found):
        low, high = right['ci']
        ax.bar(i, right['share'], width=0.6, color=color)
        ax.errorbar(i, right['share'], yerr=[[right['share'] - low], [high - right['share']]],
                    color='black', linewidth=1, capsize=4)
        ax.annotate(percent(right['share'], digits=1), (i, high), xytext=(0, 5), textcoords='offset points', ha='center')
    ax.set_xticks(range(len(found)), [name for name, _, _ in found])
    ax.tick_params(axis='x', length=0)
    ax.set_ylim(0, 1.1 * max(right['ci'][1] for _, right, _ in found))
    percent_axis(ax)
    save(fig, 'accuracy')


def percent_axis(ax):
    """Круглые деления в процентах, не выше 100 %."""
    low, high = ax.get_ylim()
    ticks = MaxNLocator(6, steps=[1, 2, 5, 10]).tick_values(low, min(high, 1))
    ax.set_yticks([t for t in ticks if low <= t <= min(high, 1) + 1e-9])
    ax.yaxis.set_major_formatter(percent)


def draw_trie(name, ylabel, series, scale=1):
    """Зависимость от числа строк справочника, обе оси логарифмические."""
    rows = load('results/bench_trie.json')['rows']
    fig, ax = figure(8, 'Число строк в справочнике', ylabel)
    for key, label, style in series:
        ax.loglog([r['size'] for r in rows], [r[key] / scale for r in rows], style, color='black', label=label)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(number)
        axis.set_minor_formatter(NullFormatter())
    legend(fig, 3)
    save(fig, name)


def draw_trie_time():
    draw_trie('trie_time', 'Время шага, мкс', [('step_scan_us', 'Просмотр всех строк', '^:'),
                                               ('step_dict_us', 'Дерево на словарях', 'o-'),
                                               ('step_compact_us', 'Компактное дерево', 's--')])


def draw_trie_memory():
    draw_trie('trie_memory', 'Память, КБ', [('dict_bytes', 'Дерево на словарях', 'o-'),
                                            ('compact_bytes', 'Компактное дерево', 's--')], scale=1024)


def draw_confidence():
    """Точность, если оставить только самые уверенные ответы."""
    rows = load('results/summary.json')['confidence']
    fig, ax = figure(7.5, 'Доля самых уверенных ответов', 'Верных среди них')
    ax.plot([r['part'] for r in rows], [r['right'] for r in rows], 'o-', color='black', clip_on=False)
    # подписаны начало, половина и все ответы; последняя подпись снизу, потому что линия подходит сверху
    for r, shift in ((rows[0], 7), (rows[len(rows) // 2 - 1], 7), (rows[-1], -16)):
        ax.annotate(percent(r['right'], digits=1), (r['part'], r['right']), xytext=(0, shift),
                    textcoords='offset points', ha='center')
    low = min(r['right'] for r in rows)
    ax.set_ylim(max(0, low - max(0.05, (1 - low) / 4)), 1)
    ax.set_xlim(0, 1.04)
    ax.set_xticks([r['part'] for r in rows])
    ax.xaxis.set_major_formatter(percent)
    percent_axis(ax)
    save(fig, 'confidence')


def draw_frequency():
    """Точность дерева и SVM на культурах с разным числом примеров в обучении."""
    rows = load('results/summary.json')['frequency']
    fig, ax = figure(8.5, 'Примеров культуры в обучении (n – число описаний в проверке)', 'Верных ответов')
    for shift, key, label, look in ((-0.21, 'best', 'Дерево, точный поиск', {'color': DARK}),
                                    (0.21, 'svm', 'TF-IDF и SVM', {'facecolor': 'white', 'edgecolor': '0.3', 'hatch': '////'})):
        bars = ax.bar([i + shift for i in range(len(rows))], [r[key] for r in rows], width=0.38, label=label, **look)
        ax.bar_label(bars, labels=[percent(r[key]) for r in rows], padding=2)
    ax.set_xticks(range(len(rows)), [f"{r['group']}\nn = {number(r['n'])}" for r in rows])
    ax.tick_params(axis='x', length=0)
    ax.set_ylim(0, 1.1 * max(max(r['best'], r['svm']) for r in rows))
    percent_axis(ax)
    legend(fig, 2)
    save(fig, 'frequency')


def draw_scale():
    """Медианное время ответа при росте справочника."""
    rows = load('results/scale.json')['rows']
    sizes = [r['size'] for r in rows]
    fig, ax = figure(8, 'Число строк в справочнике', 'Время ответа, мс')
    for key, label, style in (('greedy', 'Жадный поиск', 'o-'), ('beam', 'Лучевой поиск', '^:'),
                              ('best', 'Точный поиск', 's--')):
        ax.plot(sizes, [r[key]['ms'] for r in rows], style, color='black', label=label)
    ax.set_xscale('log')
    ax.set_xticks(sizes)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(number)
    ax.yaxis.set_major_formatter(number)
    ax.set_ylim(bottom=0)
    legend(fig, 3)
    save(fig, 'scale')


def draw_models():
    """Две языковые модели и способ без модели на двух проверочных выборках."""
    data = load('results/big/summary.json')['versus']
    sets = [('test', 'Культура,\nпервая выборка'), ('second', 'Культура,\nвторая выборка'),
            ('card_test', 'Вся карточка,\nпервая выборка'), ('card_second', 'Вся карточка,\nвторая выборка')]
    looks = [('small', 'ruGPT-3 small', {'color': LIGHT}), ('big', 'RuadaptQwen3-4B', {'color': DARK}),
             ('svm', 'Без языковой модели', {'facecolor': 'white', 'edgecolor': '0.3', 'hatch': '////'})]
    fig, ax = figure(8.5, ylabel='Верных ответов')
    for k, (key, label, look) in enumerate(looks):
        for i, (name, _) in enumerate(sets):
            right, x = data[name][key], i + 0.27 * (k - 1)
            low, high = right['ci']
            ax.bar(x, right['share'], width=0.25, label=label if i == 0 else None, **look)
            ax.errorbar(x, right['share'], yerr=[[right['share'] - low], [high - right['share']]],
                        color='black', linewidth=1, capsize=3)
            ax.annotate(f"{100 * right['share']:.1f}".replace('.', ','), (x, high), xytext=(0, 4),
                        textcoords='offset points', ha='center', fontsize=9.5)
    ax.set_xticks(range(len(sets)), [title for _, title in sets])
    ax.tick_params(axis='x', length=0)
    ax.set_ylim(0, 1.08)
    percent_axis(ax)
    legend(fig, 3)
    save(fig, 'models')


FIGURES = [(draw_crops, 'data/registry.csv'), (draw_learning, 'model/log.json'),
           (draw_accuracy, 'results/summary.json'), (draw_trie_time, 'results/bench_trie.json'),
           (draw_trie_memory, 'results/bench_trie.json'), (draw_confidence, 'results/summary.json'),
           (draw_frequency, 'results/summary.json'), (draw_scale, 'results/scale.json'),
           (draw_models, 'results/big/summary.json')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folder', default=os.path.dirname(os.path.abspath(__file__)), help='папка с данными проекта')
    os.chdir(ap.parse_args().folder)
    os.makedirs('figures', exist_ok=True)
    for draw, path in FIGURES:
        if os.path.exists(path):
            draw()
        else:
            print(f'{draw.__name__}: нет файла {path}, рисунок пропущен')


if __name__ == '__main__':
    main()
