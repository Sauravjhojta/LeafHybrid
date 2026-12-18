#!/usr/bin/env python
"""Rebuild data/images/ (the 256-pixel image cache used by every script) from the original public datasets.

The repository contains no photographs. Every image in data/manifest_master.csv is identified by the MD5 hash of its
original file, so the cache can be rebuilt from any copy of the datasets, whatever its folder layout:

    python prepare_images.py --raw-root /path/to/downloads [--workers 8]

--raw-root is searched recursively; put PlantVillage, PlantDoc and PlantCity anywhere below it (see README.md for the
download addresses). Each original file whose MD5 is in the manifest is EXIF-rotated, converted to RGB, resized to a
shorter side of 256 pixels (bicubic, never enlarged) and saved as data/images/<md5>.jpg (JPEG quality 95), exactly as in
the experiments. Images that cannot be found are listed in data/images_missing.csv.
"""
import argparse, hashlib, os, sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True
HERE = Path(__file__).resolve().parent
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
SHORT_SIDE = 256


def md5_of(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return str(path), h.hexdigest()


def resize(args):
    src, dst = args
    if os.path.exists(dst):
        return
    im = ImageOps.exif_transpose(Image.open(src)).convert('RGB')
    w, h = im.size
    k = SHORT_SIDE / min(w, h)
    if k < 1:
        im = im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.BICUBIC)
    im.save(dst, 'JPEG', quality=95)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw-root', required=True, help='folder that contains the downloaded datasets (searched recursively)')
    ap.add_argument('--data-dir', default=str(HERE / 'data'))
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    a = ap.parse_args()

    data = Path(a.data_dir)
    man = pd.read_csv(data / 'manifest_master.csv', dtype={'md5': str, 'dhash': str}, low_memory=False)
    want = dict(zip(man.md5, man.img_path))
    out = data / 'images'
    out.mkdir(parents=True, exist_ok=True)
    todo = {m for m, p in want.items() if not (data / p).exists()}
    print(f'{len(want):,} images in the manifest, {len(want) - len(todo):,} already in {out}')
    if not todo:
        return

    files = [p for p in Path(a.raw_root).rglob('*') if p.is_file() and p.suffix.lower() in EXT]
    print(f'hashing {len(files):,} files under {a.raw_root} ...')
    found = {}
    with Pool(a.workers) as pool:
        for i, (path, h) in enumerate(pool.imap_unordered(md5_of, files, chunksize=64), 1):
            if h in todo and h not in found:
                found[h] = path
            if i % 5000 == 0:
                print(f'  {i:,}/{len(files):,} hashed, {len(found):,}/{len(todo):,} matched', flush=True)

    jobs = [(found[m], str(data / want[m])) for m in todo if m in found]
    print(f'resizing {len(jobs):,} images ...')
    with Pool(a.workers) as pool:
        list(pool.imap_unordered(resize, jobs, chunksize=64))

    missing = man[man.md5.isin(todo - set(found))]
    if len(missing):
        missing[['md5', 'source', 'label', 'orig_path']].to_csv(data / 'images_missing.csv', index=False)
        print(f'{len(missing):,} images not found (by source: {missing.source.value_counts().to_dict()}); '
              f'listed in {data / "images_missing.csv"}')
        sys.exit(1)
    print(f'done: all {len(want):,} images are in {out}')


if __name__ == '__main__':
    main()
