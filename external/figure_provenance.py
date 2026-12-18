"""Provenance of every photograph shown in the paper's figures (2026-12-15, user request: prove the images are real).
Re-runs the seeded selection of panel_report/panel_figs.py WITHOUT drawing, and lists for each panel the dataset, class,
original file name in the public dataset (orig_path), MD5 of the file on disk, and whether the MD5 matches the manifest.
Output: results/provenance/figure_photos.csv"""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd
VC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(VC)); sys.path.insert(0, str(VC / 'external'))
import vit_baselines as vb
DATA = VC / 'data'
vb.import_torch(); man = vb.read_manifest(DATA)
vb.DATA = DATA; vb.log = lambda *x, **k: None
vb.RECIPE.clear(); vb.RECIPE.update({'aug': 'strong', 'bg': 0.4, 'bg_field': 'v3'})   # as in make_panel_report.py
rows = []
def add(fig, panel, r, note=''):
    p = DATA / r.img_path
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    rows.append(dict(figure=fig, panel=panel, dataset=r.source, label=r.label, file=r.img_path, original_file=r.orig_path,
                     md5_on_disk=md5, md5_matches_manifest=(md5 == r.md5), width=r.width, height=r.height, note=note))
# Fig. datasets (i_datasets.png -> fig_datasets.png): seed 2026
classes = ['Apple__healthy', 'Corn__gray_leaf_spot', 'Tomato__bacterial_spot', 'Tomato__early_blight', 'Tomato__late_blight', 'Tomato__septoria_leaf_spot']
for s in ['plantvillage', 'plantcity', 'plantdoc']:
    for j, c in enumerate(classes):
        g = man[(man.source == s) & (man.label == c)]
        if len(g):
            add('fig_datasets', f'{s} / {c}', g.sample(1, random_state=2026 + j).iloc[0])
# Fig. background swap (i_bgswap.png): seed 7; column 1 real photo, columns 3-5 composites made by our augmentation code
lab = vb.ensure_masks(man, 4); rng = np.random.default_rng(7)
for i, s in enumerate(['plantvillage', 'plantvillage', 'plantcity', 'plantdoc']):
    g = man[(man.source == s) & man.img_path.isin(lab)]
    add('fig_bgswap', f'row {i + 1}', g.sample(1, random_state=int(rng.integers(1e6))).iloc[0],
        'columns 3-5 are training composites made from this photo by the background swap (Eq. 1), labelled as such in the caption')
# Fig. leaf map (i_leafmap.png): seed 11
folds = vb.read_folds(DATA, man)
import lesion_localization as LL
rng = np.random.default_rng(11)
for src, n in [('plantdoc', 3), ('plantcity', 3)]:
    col = LL.LODO[src]; te = vb.test_rows(man, folds, col)
    te = te[(te.source == src) & ~te.label.str.endswith('healthy')]
    for k, r in enumerate(te.sample(n, random_state=int(rng.integers(1e6))).itertuples()):
        add('fig_leafmap', f'{src} column {k + 1}', r, 'overlays are model outputs (leaf score, lesion weights, Grad-CAM)')
# Fig. classes (i_classes.png): seed 99
for c in ['Tomato__yellow_leaf_curl_virus', 'Tomato__spider_mites', 'Corn__gray_leaf_spot']:
    for src in ['plantvillage', 'plantcity', 'plantdoc']:
        g = man[(man.source == src) & (man.label == c)]
        for t, r in enumerate(g.sample(min(3, len(g)), random_state=99).itertuples() if len(g) else []):
            add('fig_classes', f'{c} / {src} #{t + 1}', r)
pd.DataFrame(rows).to_csv(VC / 'results' / 'provenance' / 'figure_photos.csv', index=False)
d = pd.DataFrame(rows); print(d.groupby('figure').size().to_string()); print('all MD5 match manifest:', bool(d.md5_matches_manifest.all()))
print(d[['figure','dataset','original_file']].drop_duplicates('figure').to_string())

# ---- same picture as the original download? 64-bit difference hash (9x8 grey, as for PlantWild de-duplication),
# robust to the 256-px re-encoding; Hamming distance to the hash stored in the manifest when the originals were read.
from PIL import Image, ImageOps
def dh(p):
    im = ImageOps.exif_transpose(Image.open(p)).convert('RGB')
    g = np.asarray(im.convert('L').resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return int.from_bytes(np.packbits((g[:, 1:] > g[:, :-1]).flatten()).tobytes(), 'big')
mm = man.set_index('img_path')
d['manifest_md5_of_original'] = d.file.map(mm.md5)
d['dhash_distance_to_original'] = [bin(dh(DATA / f) ^ int(str(mm.dhash[f]).zfill(16), 16)).count('1') for f in d.file]
rnd = man.sample(200, random_state=0)
base = [bin(dh(DATA / a) ^ int(str(b).zfill(16), 16)).count('1') for a, b in zip(rnd.img_path, rnd.dhash.sample(frac=1, random_state=1))]
d.to_csv(VC / 'results' / 'provenance' / 'figure_photos.csv', index=False)
print('dhash distance figure photo vs its original: max', d.dhash_distance_to_original.max(), 'mean', round(d.dhash_distance_to_original.mean(), 2))
print('dhash distance between unrelated images: mean', round(np.mean(base), 1), 'min', min(base))
