"""Чтение центрального фрагмента MP4 с общей временной шкалой для видео и звука."""
import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

import av
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SR = 48000
SECONDS = 4
FPS = 1
IMAGE = 336


class RemoteVideo:
    """Объект файла с произвольным доступом через HTTP Range, без хранения целого видео."""
    def __init__(self, row):
        self.url = row['video_url']
        self.size = int(row['size_bytes'])
        self.pos = 0
        self.chunks = []

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        pos = (0, self.pos, self.size)[whence] + offset
        if pos < 0:
            raise OSError("Отрицательная позиция")
        self.pos = pos
        return pos

    def read(self, n):
        if self.pos >= self.size:
            return b''
        for start, data in reversed(self.chunks):
            if start <= self.pos < start + len(data):
                break
        else:
            start = self.pos
            length = (2 if start == 0 else 10) * 1024**2
            end = min(start + max(length, n), self.size) - 1
            header = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
            with urlopen(Request(self.url, headers=header), timeout=80) as r:
                if r.status != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end}/{self.size}':
                    raise IOError("Сервер не подтвердил диапазон байтов MP4")
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError("Часть файла загружена не полностью")
            self.chunks.append((start, data))
            self.chunks = self.chunks[-6:]
        part = data[self.pos - start:self.pos - start + n]
        self.pos += len(part)
        return part


def extract(source):
    """Первые кадры после заданных моментов и соответствующие им отсчёты звука."""
    with av.open(source, format="mp4") as clip:
        if not clip.streams.video or not clip.streams.audio:
            raise ValueError("Нужны обе дорожки")
        v, a = clip.streams.video[0], clip.streams.audio[0]
        v.thread_count = 1
        length = clip.duration / av.time_base
        if length < SECONDS:
            raise ValueError(f"Длина видео меньше {SECONDS} с")
        origin = (clip.start_time or 0) / av.time_base
        start = origin + (length - SECONDS) / 2
        times = start + (np.arange(SECONDS * FPS) + 0.5) / FPS
        sound = np.zeros(SECONDS * SR, dtype='float32')
        present = np.zeros_like(sound, dtype=bool)
        conv = av.AudioResampler(format="fltp", layout="mono", rate=SR)
        frames, pts = [], []
        clip.seek(round(start * av.time_base), backward=True, any_frame=False)
        for frame in clip.decode(v, a):
            if frame.pts is None:
                continue
            t = float(frame.pts * frame.time_base)
            if isinstance(frame, av.VideoFrame):
                if len(frames) < len(times) and t >= times[len(frames)] - 1e-6:
                    rgb = frame.to_image().resize((IMAGE, IMAGE), Image.Resampling.BILINEAR)
                    frames.append(np.asarray(rgb))
                    pts.append(t)
            else:
                for piece in conv.resample(frame):
                    offset = round((float(piece.pts * piece.time_base) - start) * SR)
                    lo, hi = max(0, offset), min(len(sound), offset + piece.samples)
                    if hi > lo:
                        sound[lo:hi] = piece.to_ndarray().ravel()[lo - offset:hi - offset]
                        present[lo:hi] = True
            if len(frames) == len(times) and t > start + SECONDS + 0.1:
                break
            if t > start + SECONDS + 3:
                break
        if len(pts) != len(times) or max(abs(np.asarray(pts) - times)) > 0.25:
            raise ValueError(f"Пропущены кадры в интервале {times}: {pts}")
        if present.mean() < 0.98 or not np.isfinite(sound).all():
            raise ValueError(f"Покрытие аудио {present.mean():.3f}")
        return dict(frames=np.stack(frames), sound=sound, duration=length, start=start,
                    pts=np.array(pts), coverage=present.mean(), rms=float(np.sqrt((sound**2).mean())))


def prepare(row, cache, source_dir=None):
    key = row['video_id']
    path = cache / f'{key}.npz'
    if path.exists():
        return f'{key} уже обработан'
    for attempt in range(3):
        try:
            src = str(source_dir / f'{key}.mp4') if source_dir else RemoteVideo(row)
            result = extract(src)
            break
        except Exception as exc:
            if source_dir or attempt == 2:
                raise
            print(f"{key} повтор {attempt + 1}: {str(exc)[:155]}", flush=True)
            time.sleep(2**attempt)
    temp = path.with_suffix('.partial')
    with temp.open('wb') as file:
        np.savez(file, **result)
    temp.replace(path)
    return f"{key} t={result['start']:.2f} rms={result['rms']:.6f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / 'cache' / 'clips')
    parser.add_argument('--source-dir', type=Path, help='Локальные файлы <video_id>.mp4')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    with (ROOT / 'data/manifest.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    errors = []
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(prepare, row, args.cache, args.source_dir): row['video_id'] for row in rows}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                print(f"{i}/{len(rows)}", job.result(), flush=True)
            except Exception as e:
                errors.append(jobs[job])
                print("Ошибка", jobs[job], str(e)[:240], flush=True)
    if errors:
        raise SystemExit(f'Проверьте доступность файлов и повторите запуск: {errors}')


if __name__ == '__main__':
    main()
