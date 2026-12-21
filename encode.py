"""Извлечение и упаковка трёх представлений одного и того же фрагмента."""
import csv
import argparse
import time
from pathlib import Path
import numpy as np
import torch

from encoder import PEAV, MODEL, REVISION
from prepare import ROOT, SECONDS, FPS, SR, IMAGE


def run(single, target, model):
    with np.load(single) as clip:
        frames, sound = clip['frames'], clip['sound']
        if frames.shape != (SECONDS*FPS, IMAGE, IMAGE, 3) or sound.shape != (SECONDS * SR,):
            raise ValueError(f'Некорректный размер входных данных {single}')
        encoded = model(frames, sound)
        for key in ('duration', 'start', 'pts', 'coverage', 'rms'):
            encoded[key] = clip[key]
    with target.with_suffix('.tmp').open("wb") as file:
        np.savez(file, **encoded)
    target.with_suffix('.tmp').replace(target)


def merge(ids, features, result):
    pairs, info = [], []
    for key in ids:
        with np.load(features / f"{key}.npz") as z:
            pairs.append({name: z[name] for name in ('joint', 'video', 'audio')})
            info.append([key, float(z['duration']), float(z['start']), float(z['coverage']),
                         float(z['rms']), *z['pts']])
    result.mkdir(parents=True, exist_ok=True)
    arrays = {name: np.stack([r[name] for r in pairs]) for name in pairs[0]}
    np.savez_compressed(result / 'features.npz', video_id=np.array(ids),
                        model=MODEL, revision=REVISION, **arrays)
    with (result / 'clips.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['video_id', 'duration_s', 'start_s', 'coverage', 'rms'] +
                        [f'frame_{j+1}_s' for j in range(SECONDS*FPS)])
        writer.writerows(info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', help='Локальный каталог facebook/pe-av-small')
    parser.add_argument('--clips', type=Path, default=ROOT / 'cache/clips')
    parser.add_argument('--features', type=Path, default=ROOT / 'cache/features')
    parser.add_argument('--result', type=Path, default=ROOT / 'data')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--wait', type=int, default=0, help='Предельное ожидание новых файлов в секундах')
    args = parser.parse_args()
    args.features.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with (ROOT / 'data/manifest.csv').open(encoding='utf-8') as f:
        ids = [r['video_id'] for r in csv.DictReader(f)]
    model = None
    last = time.monotonic()
    while True:
        pending = [i for i in ids if not (args.features / f"{i}.npz").exists()]
        if not pending:
            break
        ready = [i for i in pending if (args.clips / f"{i}.npz").exists()]
        if not ready:
            if time.monotonic() - last > args.wait:
                raise FileNotFoundError(f'Нет клипов {pending}. Выполните prepare.py')
            time.sleep(2)
            continue
        if model is None:
            model = PEAV(args.model_dir)
        i = ready[0]
        start = time.monotonic()
        run(args.clips / f"{i}.npz", args.features / f"{i}.npz", model)
        last = time.monotonic()
        print(f"{len(ids)-len(pending)+1}/{len(ids)} {i} {last-start:.2f} с", flush=True)
    merge(ids, args.features, args.result)


if __name__ == "__main__":
    main()
