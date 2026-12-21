"""Проверка одного сохранённого примера или классификация собственного видео."""
import argparse
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def classify(file, vector):
    with np.load(file) as head:
        labels = list(head['labels'])
        x = vector.astype(np.float64) - head['center']
        x /= max(np.linalg.norm(x), 1e-12)
        logits = head['weight'] @ x + head['bias']
    values = np.exp(logits - logits.max())
    return labels, values / values.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--id', help='Идентификатор видео из manifest.csv')
    source.add_argument('--video', type=Path, help='Новый MP4 со звуком длиной не менее четырёх секунд')
    parser.add_argument('--model-dir', help='Локальный каталог PE-AV Small')
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    if args.id is not None:
        with (args.results / 'predictions.csv').open(encoding='utf-8') as f:
            rows = {r['video_id']: r for r in csv.DictReader(f)}
        if args.id not in rows:
            parser.error('Идентификатора нет в выборке. См. data/manifest.csv')
        row = rows[args.id]
        path = args.results / 'models' / f"joint_fold{row['fold']}.npz"
        with np.load(ROOT / 'data/features.npz') as data:
            vector = data['joint'][list(data['video_id']).index(args.id)]
        print(f"Видео {args.id}, тестовая часть {row['fold']}, метка {row['actual']}")
        print(row['task_name'])
    else:
        import torch
        from prepare import extract
        from encoder import PEAV
        if not args.video.is_file():
            parser.error('Файл MP4 не найден')
        torch.set_num_threads(args.threads)
        clip = extract(str(args.video))
        print(f"Начало фрагмента {clip['start']:.3f} с")
        vector = PEAV(args.model_dir)(clip['frames'], clip['sound'])['joint']
        path = args.results / 'models/joint_all.npz'
    names, probs = classify(path, vector)
    print("Ответ модели Video + Audio")
    for j in np.argsort(-probs):
        print(f"{names[j]:22s}{probs[j]:8.2%}")


if __name__ == '__main__':
    main()
