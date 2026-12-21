"""Независимый пересчёт результатов из весов, признаков и разметки. Нужен только NumPy."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def similar(first, second):
    np.testing.assert_allclose(first, second, rtol=1e-8, atol=1e-10)


def check(data, out):
    manifest = read(data / 'manifest.csv')
    clips = read(data / 'clips.csv')
    pred = read(out / 'predictions.csv')
    folds = read(out / 'folds.csv')
    history = read(out / 'history.csv')
    summary = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
    configs = summary['settings']
    labels = configs['labels']
    k = len(labels)
    n = len(manifest)
    order = [r['video_id'] for r in manifest]
    assert len(set(order)) == n == len(pred)
    assert order == [r['video_id'] for r in pred] == [r['video_id'] for r in clips]
    assert all(r['actual'] == m['category_2'] and r['task_id'] == m['task_id']
               for r, m in zip(pred, manifest))
    for clip in clips:
        start = float(clip['start_s'])
        assert float(clip['coverage']) >= .98 and float(clip['rms']) > 0
        assert abs(float(clip['duration_s']) / 2 - start - 2) < .1
        for j in range(4):
            assert -.000002 < float(clip[f'frame_{j+1}_s']) - start - .5 - j <= .25
    targets = np.array([labels.index(r['category_2']) for r in manifest])
    tasks = np.array([r['task_id'] for r in manifest])
    part = np.array([int(r['fold']) for r in pred])
    assert set(part) == set(range(1, configs['folds'] + 1))
    for task in np.unique(tasks):
        assert np.unique(part[tasks == task]).size == 1
    print(f"Проверено роликов — {n}, задач — {len(set(tasks))}. Пересечений между частями нет.")
    with np.load(data / 'features.npz') as features:
        assert order == list(features['video_id'])
        for mode in ('joint', 'video', 'audio', 'prior'):
            p = np.zeros((n, k))
            for f in sorted(set(part)):
                test = part == f
                valid = part == f % configs['folds'] + 1
                train = ~(test | valid)
                if mode == 'prior':
                    p[test] = np.bincount(targets[train], minlength=k) / train.sum()
                    continue
                log = [r for r in history if r['mode'] == mode and int(r['fold']) == f]
                assert len(log) == configs['epochs']
                pick = min(log, key=lambda r: float(r['val_loss']))
                row, = [r for r in folds if r['mode'] == mode and int(r['fold']) == f]
                assert (train.sum(), valid.sum(), test.sum()) == tuple(int(row[x]) for x in ('n_train','n_val','n_test'))
                x = features[mode].astype('float64')
                assert x.shape == (n, 1024) and np.isfinite(x).all()
                np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
                avg = x[train].mean(axis=0)
                with np.load(out / 'models' / f'{mode}_fold{f}.npz') as model:
                    similar(model['center'], avg)
                    assert labels == list(model['labels'])
                    assert int(pick['epoch']) == int(model['epoch']) == int(row['epoch'])
                    z = x[test] - avg
                    z /= np.linalg.norm(z, axis=1, keepdims=True)
                    logits = z @ model['weight'].T + model['bias']
                    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
                    p[test] = exp / exp.sum(axis=1, keepdims=True)
                assert (p[test].argmax(1) == targets[test]).sum() == int(row['correct'])
            stored = np.array([[float(r[f'{mode}_p{i}']) for i in range(k)] for r in pred])
            similar(p, stored)
            similar(p.sum(axis=1), 1)
            assert [labels[i] for i in p.argmax(1)] == [r[mode] for r in pred]
            cm = np.zeros((k,k), int)
            np.add.at(cm, (targets, p.argmax(1)), 1)
            actual = summary[mode]
            assert cm.tolist() == actual['confusion']
            tp = cm.diagonal()
            precision = tp / np.maximum(cm.sum(axis=0), 1)
            recall = tp / cm.sum(axis=1)
            f1 = 2 * tp / (cm.sum(axis=0) + cm.sum(axis=1))
            top2 = (np.argsort(-p, axis=1)[:, :2] == targets[:, None]).any(axis=1).mean()
            for name, value in [('accuracy', tp.sum()/n), ('precision', precision.mean()),
                                ('recall', recall.mean()), ('f1', f1.mean()), ('top2', top2)]:
                similar(actual[name], value)
            print(f"{mode:6s}  {tp.sum():3d}/{n}  Accuracy {tp.sum()/n:.2%}  F1 {f1.mean():.2%}  Top-2 {top2:.2%}")
        with np.load(out / 'models/joint_all.npz') as model:
            assert int(model['epoch']) == np.median([int(r['epoch']) for r in folds if r['mode']=='joint'])
            similar(model['center'], features['joint'].astype('float64').mean(0))
    print("Веса, выбор эпох, прогнозы, матрицы ошибок и метрики согласованы.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit('Запустите Python без флага -O')
    check(args.data, args.out)
