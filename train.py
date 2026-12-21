"""Обучение классификатора PE-AV Small и оценка на пяти разбиениях по task_id."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, top_k_accuracy_score

ROOT = Path(__file__).resolve().parent
LABELS = ('Individual Sports', 'Outdoor Recreation', 'Team Sports')
MODES = ('joint', 'video', 'audio')
SEED, FOLDS, EPOCHS = 42, 5, 100
LR, DECAY = 0.01, 0.01
K = len(LABELS)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_data(folder):
    with (folder / 'manifest.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    ids = [r['video_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Повтор video_id')
    y = np.array([LABELS.index(r['category_2']) for r in rows])
    groups = np.array([int(r['task_id']) for r in rows])
    with np.load(folder / 'features.npz') as z:
        if ids != list(z['video_id']):
            raise ValueError('Порядок идентификаторов в CSV и NPZ не совпадает')
        x = {name: z[name].astype(np.float64) for name in MODES}
        for name, vec in x.items():
            if vec.shape != (len(ids), 1024) or not np.allclose(np.linalg.norm(vec, axis=1), 1):
                raise ValueError(f'Некорректны векторы {name}')
    return rows, x, y, groups


def split(y, groups):
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    parts = np.full(len(y), -1, dtype=int)
    for i, (_, test) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
        parts[test] = i
    if np.any(parts < 0) or any(np.unique(parts[groups == g]).size != 1 for g in set(groups)):
        raise ValueError('Группы разделены неверно')
    if any(len(set(y[parts == f])) != K for f in range(FOLDS)):
        raise ValueError('В части отсутствует категория')
    return parts


def metrics(y, probabilities):
    pred = probabilities.argmax(axis=1)
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=range(K), zero_division=0)
    top2 = top_k_accuracy_score(y, probabilities, k=2, labels=np.arange(K))
    return dict(n=int(len(y)), correct=int((y == pred).sum()), accuracy=float((y == pred).mean()),
                precision=float(p.mean()), recall=float(r.mean()), f1=float(f.mean()),
                top2=float(top2), top2_correct=round(top2 * len(y)),
                confusion=confusion_matrix(y, pred, labels=range(K)).tolist(),
                by_class=[dict(label=LABELS[k], n=int(n[k]), precision=float(p[k]),
                               recall=float(r[k]), f1=float(f[k])) for k in range(K)])


def fit(features, y, train_idx, valid_idx=None, epochs=EPOCHS):
    # Статистики и веса классов вычисляются только по обучающей части.
    X = torch.from_numpy(features)
    target = torch.tensor(y, dtype=torch.long)
    center = X[train_idx].mean(dim=0)
    X = normalize(X - center, dim=1)
    counts = torch.bincount(target[train_idx], minlength=K).double()
    weights = len(train_idx) / (K * counts)
    criterion = nn.CrossEntropyLoss(weight=weights)
    layer = nn.Linear(X.shape[1], K, dtype=torch.float64)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    opt = torch.optim.AdamW(layer.parameters(), lr=LR, weight_decay=DECAY)
    best, history = None, []
    for epoch in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        loss = criterion(layer(X[train_idx]), target[train_idx])
        loss.backward()
        opt.step()
        with torch.no_grad():
            if valid_idx is None:
                if epoch != epochs:
                    continue
                score = 0.0
            else:
                record = {'epoch': epoch}
                for key, idx in [('train', train_idx), ('val', valid_idx)]:
                    logits = layer(X[idx])
                    record[key + '_loss'] = criterion(logits, target[idx]).item()
                    record[key + '_acc'] = (logits.argmax(1) == target[idx]).double().mean().item()
                history.append(record)
                score = record['val_loss']
            if best is None or score < best['val_loss']:
                best = dict(center=center.numpy().copy(), weight=layer.weight.numpy().copy(),
                            bias=layer.bias.numpy().copy(), epoch=epoch, val_loss=score)
    return best, history


def predict(head, vectors):
    x = vectors - head['center']
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    z = x @ head['weight'].T + head['bias']
    values = np.exp(z - z.max(axis=1, keepdims=True))
    return values / values.sum(axis=1, keepdims=True)


def save_model(path, head):
    np.savez_compressed(path, labels=np.array(LABELS), epoch=head['epoch'],
                        center=head['center'], weight=head['weight'], bias=head['bias'])


def experiment(data, out):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    rows, x, y, groups = read_data(data)
    parts = split(y, groups)
    models = out / 'models'
    models.mkdir(exist_ok=True, parents=True)
    history, scores = [], []
    answers = {mode: np.zeros((len(y), K)) for mode in (*MODES, 'prior')}
    chosen = []
    for fold in range(FOLDS):
        val_fold = (fold + 1) % FOLDS
        test = np.flatnonzero(parts == fold)
        valid = np.flatnonzero(parts == val_fold)
        train = np.flatnonzero((parts != fold) & (parts != val_fold))
        answers['prior'][test] = np.bincount(y[train], minlength=K) / len(train)
        for mode in MODES:
            head, log = fit(x[mode], y, train, valid)
            history.extend(dict(mode=mode, fold=fold+1, **record) for record in log)
            # Тестовая часть используется только после фиксации лучшей эпохи.
            prob = predict(head, x[mode][test])
            answers[mode][test] = prob
            result = metrics(y[test], prob)
            scores.append(dict(mode=mode, fold=fold+1, val_fold=val_fold+1, n_train=len(train),
                               n_val=len(valid), n_test=len(test), epoch=head['epoch'],
                               val_loss=head['val_loss'], correct=result['correct'],
                               accuracy=result['accuracy'], f1=result['f1'], top2=result['top2']))
            save_model(models / f'{mode}_fold{fold+1}.npz', head)
            if mode == 'joint':
                chosen.append(head['epoch'])
    records = []
    for i, row in enumerate(rows):
        rec = dict(video_id=row['video_id'], task_id=row['task_id'], task_name=row['task_name'],
                   fold=parts[i]+1, actual=LABELS[y[i]])
        for name, prob in answers.items():
            rec[name] = LABELS[prob[i].argmax()]
            for j in range(K):
                rec[f'{name}_p{j}'] = float(prob[i, j])
        records.append(rec)
    summary = {k: metrics(y, v) for k, v in answers.items()}
    # Отдельная модель для новых MP4. Её ответы не входят в оценку качества.
    final_epochs = int(np.median(chosen))
    final, _ = fit(x['joint'], y, np.arange(len(y)), epochs=final_epochs)
    save_model(models / 'joint_all.npz', final)
    summary['settings'] = dict(labels=LABELS, seed=SEED, folds=FOLDS, epochs=EPOCHS,
                               lr=LR, weight_decay=DECAY, final_epochs=final_epochs)
    write_csv(out / 'history.csv', history)
    write_csv(out / 'folds.csv', scores)
    write_csv(out / 'predictions.csv', records)
    (out / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('Режим        Верно   Accuracy  Precision  Recall   F1-macro  Top-2')
    for key in ('prior', 'audio', 'video', 'joint'):
        result = summary[key]
        cells = [f"{result[m]:8.2%}" for m in ['accuracy', 'precision', 'recall', 'f1', 'top2']]
        print(f"{key:10s} {result['correct']:3d}/{len(y)} ", ' '.join(cells))
    print("Матрица ошибок Video + Audio")
    print(np.array(summary['joint']['confusion']))
    print("Эпохи по валидации", chosen)
    print("Эпохи итоговой модели", final_epochs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    experiment(args.data, args.out)
