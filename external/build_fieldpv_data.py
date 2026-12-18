"""Builds data_fieldpv/ for the Field-PV benchmark of Gui et al. 2021 (Comput. Electron. Agric. 191:106523):
train + validate on the full 38-class PlantVillage colour set, test on the 665 Field-PV web images.
Same layout as data/ (manifest_master.csv, images/ at 256 px), so vit_baselines.py runs on it unchanged:
    python vit_baselines.py train --model X --data-dir data_fieldpv --out-dir results_fieldpv --splits split_fieldpv38
Run:  python external/build_fieldpv_data.py   (CPU, a few minutes)"""
import hashlib, re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from vit_baselines import _resize

BENCH = HERE.parent / 'benchmarks'
PV = BENCH / 'pv_full' / 'raw' / 'color'
FPV = BENCH / 'fieldpv' / 'Field-PV'
OUT = HERE / 'data_fieldpv'
VAL_SHARE, SEED = 0.15, 0
EXT = {'.jpg', '.jpeg', '.png'}


def norm(s):
    return re.sub(r'[^a-z]', '', s.lower())


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


def main():
    pv_classes = sorted(d.name for d in PV.iterdir() if d.is_dir())
    assert len(pv_classes) == 38, len(pv_classes)
    key = {norm(c): c for c in pv_classes}
    rows = []
    for c in pv_classes:
        rows += [(str(f), c, 'plantvillage') for f in sorted((PV / c).iterdir()) if f.suffix.lower() in EXT]
    n_pv = len(rows)
    for d in sorted(FPV.iterdir()):
        k = norm(d.name[2:])
        k = {'tomatospidermitestwospottedspidermite': norm('Tomato___Spider_mites Two-spotted_spider_mite')}.get(k, k)
        assert k in key, d.name
        rows += [(str(f), key[k], 'fieldpv') for f in sorted(d.iterdir()) if f.suffix.lower() in EXT]
    man = pd.DataFrame(rows, columns=['orig_path', 'label', 'source'])
    print(f'PlantVillage {n_pv:,} images, Field-PV {len(man) - n_pv} images, {man.label.nunique()} classes')
    assert man[man.source == 'fieldpv'].label.nunique() == 38
    with Pool(8) as pool:
        man['md5'] = pool.map(md5, man.orig_path, chunksize=256)
    dup = man.duplicated('md5', keep='first')            # byte-identical copies: keep one (the first is PlantVillage)
    print(f'dropped {int(dup.sum())} byte-identical duplicates ({int((dup & (man.source == "fieldpv")).sum())} in Field-PV)')
    man = man[~dup].reset_index(drop=True)
    man['img_path'] = 'images/' + man.md5 + '.jpg'
    man['orig_class'] = man.label
    man['crop'] = man.label.str.split('___').str[0]

    rng = np.random.RandomState(SEED)
    split = pd.Series('test', index=man.index)
    for c, g in man[man.source == 'plantvillage'].groupby('label'):
        idx = rng.permutation(g.index.values)
        n_val = int(round(len(idx) * VAL_SHARE))
        split[idx[:n_val]] = 'val'; split[idx[n_val:]] = 'train'
    man['split_fieldpv38'] = split

    (OUT / 'images').mkdir(parents=True, exist_ok=True)
    with Pool(8) as pool:
        pool.map(_resize, [(s, str(OUT / d)) for s, d in zip(man.orig_path, man.img_path)], chunksize=128)
    man.to_csv(OUT / 'manifest_master.csv', index=False)
    # recipe bg_field=v3 reads a field-mask index; training here is lab-only, so it is empty
    (OUT / 'masks_v3').mkdir(exist_ok=True)
    pd.DataFrame(columns=['md5', 'ok', 'source']).to_csv(OUT / 'masks_v3' / 'index.csv', index=False)
    print(man.groupby('source').split_fieldpv38.value_counts().to_string())
    print('test images per class:', man[man.split_fieldpv38 == 'test'].label.value_counts().min(), 'min')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
