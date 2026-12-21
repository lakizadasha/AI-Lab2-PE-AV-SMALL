"""Создание автономной страницы для изучения ответов классификатора."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def generate(folder, output):
    summary = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    labels = summary["settings"]["labels"]
    items = []
    with (folder / 'predictions.csv').open(encoding='utf-8') as file:
        for r in csv.DictReader(file):
            item = dict(id=r['video_id'], name=r['task_name'], actual=labels.index(r['actual']),
                        fold=int(r['fold']), task=r['task_id'])
            for mode in ('joint', 'audio', 'video', 'prior'):
                item[mode] = [float(r[f'{mode}_p{i}']) for i in range(len(labels))]
            items.append(item)
    payload = json.dumps(items, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    template = (ROOT / 'viewer.template.html').read_text(encoding='utf-8')
    output.write_text(template.replace('@@DATA@@', payload), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--out', type=Path, default=ROOT / 'results.html')
    args = parser.parse_args()
    generate(args.results, args.out)
