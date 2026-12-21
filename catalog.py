"""Повторная сборка списка видео из двух файлов HowTo100M."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
import pyarrow.parquet as pq

REVISION = "d9aeee0b462321f4b7b9d040df878070675513f8"
BASE = f"https://huggingface.co/datasets/TornadoLabs/howto100m/resolve/{REVISION}/"
HASHES = {
    'captions.parquet': '7b625d58832f70737a898c77c2feb2ed71ac2f6774ed935e5b4f21bf3c481687',
    'metadata.jsonl': '24ce545baaa5ea0a02ad0ca1cbb58ff4e650f163f6936cc8c3b8a12933afc885'
}
ROOT = Path(__file__).resolve().parent


def obtain(folder, filename):
    location = folder / filename
    if not location.exists():
        temp = location.with_suffix('.partial')
        with urlopen(BASE + filename, timeout=180) as r, temp.open('wb') as stream:
            copyfileobj(r, stream)
        temp.replace(location)
    with location.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != HASHES[filename]:
        raise IOError(f"Не совпала контрольная сумма {filename}")
    return location


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / 'cache/source')
    parser.add_argument('--out', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    annotations = obtain(args.cache, "captions.parquet")
    metadata = obtain(args.cache, "metadata.jsonl")
    annotations_n = pq.ParquetFile(annotations).metadata.num_rows
    sports = pq.read_table(annotations, filters=[('category_1', '=', 'Sports and Fitness')]).to_pylist()
    hosted = {}
    with metadata.open(encoding='utf-8') as f:
        for line in f:
            if '"published"' in line:
                r = json.loads(line)
                if r['availability'] == 'published' and r['video_url']:
                    hosted[r['video_id']] = r
    rows = []
    for annotation in sports:
        record = hosted.get(annotation['video_id'])
        if record:
            rows.append({**annotation, 'size_bytes': record['size_bytes'], 'video_url': record['video_url']})
    rows.sort(key=lambda r: (r['category_2'], r['size_bytes']))
    if len(set(r['video_id'] for r in rows)) != len(rows):
        raise ValueError('Повтор идентификатора')
    keys = ['video_id', 'category_1', 'category_2', 'rank', 'task_id', 'task_name', 'size_bytes', 'video_url']
    with (ROOT / 'data/excluded.csv').open(encoding='utf-8') as file:
        excluded = {item['video_id'] for item in csv.DictReader(file)}
    if not excluded.issubset({r['video_id'] for r in rows}):
        raise ValueError('Не найдены исключённые ролики в исходном каталоге')
    used = [r for r in rows if r['video_id'] not in excluded]
    for name, entries in [('candidates.csv', rows), ('manifest.csv', used)]:
        with (args.out / name).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
            writer.writeheader()
            writer.writerows(entries)
    counts = dict(revision=REVISION, annotations=annotations_n, published=len(hosted),
                  sports=len(sports), selected=len(rows), usable=len(used),
                  tasks=len(set(r['task_id'] for r in used)))
    counts['classes'] = {}
    for value in sorted(set(r['category_2'] for r in sports)):
        source = [r for r in sports if r['category_2'] == value]
        subset = [r for r in rows if r['category_2'] == value]
        final = [r for r in used if r['category_2'] == value]
        counts['classes'][value] = dict(annotations=len(source), videos=len(subset),
                                        usable=len(final), tasks=len(set(r['task_id'] for r in final)))
    text = json.dumps(counts, ensure_ascii=False, indent=2)
    (args.out / 'coverage.json').write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
