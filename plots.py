"""Графики по журналу обучения и независимым тестовым ответам."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
BLUE = '#204661'
ORANGE = '#A84B25'
TEAL = '#156A69'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman','Liberation Serif','DejaVu Serif'],
                     'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#79858b', 'axes.labelcolor': '#151d21', 'savefig.dpi': 250,
                     'axes.unicode_minus': False})


def save(fig, target):
    fig.savefig(target, facecolor='white', bbox_inches='tight', pad_inches=.055)
    plt.close(fig)


def history_chart(folder, output):
    with (folder / 'history.csv').open(encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['mode'] == 'joint']
    epochs = sorted({int(row['epoch']) for row in rows})
    order = sorted(rows, key=lambda row: (int(row['fold']), int(row['epoch'])))
    fig, axes = plt.subplots(2, 1, figsize=(7.35, 4.60), sharex=True)
    for ax, metric in zip(axes, ('loss', 'acc')):
        for group, label, color, ls in [('train', 'Обучение', BLUE, '-'), ('val', 'Валидация', ORANGE, '--')]:
            values = np.array([float(r[group+'_'+metric]) for r in order]).reshape(-1, len(epochs))
            mean = values.mean(axis=0) * (100 if metric == 'acc' else 1)
            ax.plot(epochs, mean, linewidth=1.8, color=color, label=label, ls=ls)
        ax.set_xlim(1, max(epochs))
        ax.grid(axis='y', color='#d5dadf', lw=.7)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'.replace('.', ',')))
    axes[0].set_ylabel('Потери')
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylabel('Accuracy, %')
    axes[1].set_ylim(bottom=0, top=105)
    axes[1].set_xlabel('Эпоха')
    axes[1].set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, borderaxespad=0)
    fig.subplots_adjust(hspace=.16)
    save(fig, output / 'learning.png')


def matrix_chart(summary, output):
    cm = np.array(summary['joint']['confusion'])
    rel = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.15, 3.78))
    pal = LinearSegmentedColormap.from_list('ink', ['#f5f8fa','#bfd4df','#40758d','#103950'])
    ax.imshow(rel, vmin=0, vmax=1, cmap=pal, aspect='auto')
    labels = ['Индивидуальный\nспорт','Активный\nотдых','Командный\nспорт']
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel('Прогноз модели', labelpad=9, weight='bold')
    ax.set_ylabel('Разметка', labelpad=10, weight='bold')
    for i in range(3):
        for j in range(3):
            color = 'white' if rel[i,j] >= .57 else '#112f41'
            ax.text(j, i-.111, str(cm[i,j]), ha='center', va='center', color=color, size=17, weight='bold')
            ax.text(j, i+.185, f"{rel[i,j]*100:.1f} %".replace('.', ','), ha='center', va='center',
                    color=color, size=11.5)
    for line in (.5, 1.5):
        ax.axhline(line, color='white', lw=2)
        ax.axvline(line, color='white', lw=2)
    ax.tick_params(which='both', length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, output / 'matrix.png')


def clip_chart(cache, output, key='3pPk5ojdIbg'):
    with np.load(cache / f'{key}.npz') as clip:
        frames, sound, times = clip['frames'], clip['sound'], clip['pts']
        start = float(clip['start'])
    fig = plt.figure(figsize=(7.35, 3.25))
    grid = fig.add_gridspec(2,4, height_ratios=(1.68, 0.9), wspace=.045, hspace=.08,
                           left=.04, right=.997, bottom=.14, top=.885)
    for j in range(4):
        ax = fig.add_subplot(grid[0,j])
        ax.imshow(frames[j])
        ax.axis('off')
        ax.set_title(f'{times[j]:.2f} с'.replace('.', ','), pad=4)
    ax = fig.add_subplot(grid[1,:])
    signal = sound.reshape(-1, 80)
    t = start + np.arange(len(signal)) * 80 / 48000
    ax.fill_between(t, signal.min(axis=1), signal.max(axis=1), color=TEAL, lw=.5)
    ax.axhline(0, color=TEAL, lw=.6)
    for j in range(1, 4):
        ax.axvline(start+j, color='#7b8d95', ls='--', lw=1)
    ax.set_xlim(start,start+4)
    ax.set_xticks(start + np.arange(5), [f'{start+i:.2f}'.replace('.', ',') for i in range(5)])
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Время от начала видео, с')
    save(fig, output / 'fragment.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--clips', type=Path, help='Каталог клипов для иллюстрации предобработки')
    args = parser.parse_args()
    output = args.results / 'figures'
    output.mkdir(exist_ok=True, parents=True)
    history_chart(args.results, output)
    summary = json.loads((args.results / 'metrics.json').read_text(encoding='utf-8'))
    matrix_chart(summary, output)
    if args.clips:
        clip_chart(args.clips, output)


if __name__ == '__main__':
    main()
