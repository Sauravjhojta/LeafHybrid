"""Score the automatic leaf masks against the hand-drawn ones (mask_gt/labels.json from labeller.html).

Usage:  python mask_gt/score_masks.py [labels.json]
Output: results/mask_gt/report.md, results/mask_gt/per_image.csv

Methods scored (where the image has one):
  lab        leaf_mask() colour rule, PlantVillage only (data/masks/)
  dsal       DSAL centre leaf (data/masks_dsal/<md5>.png)
  dsal_fg    DSAL union of near leaves (data/masks_dsal/<md5>_fg.png), what bg_field='fg' trains with
"Coverage" = % of labelled images that got a mask. IoU is over the covered images only. "Wrong" = covered with IoU < 0.5:
those masks paste the wrong pixels during background swap, which is worse than having no mask.
The last section checks whether DSAL's own quality numbers (index.csv) predict IoU, to choose a reject threshold.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / 'data'
OUT = ROOT / 'results' / 'mask_gt'
METHODS = {'lab': lambda m: DATA / 'masks' / f'{m}.png',
           'dsal': lambda m: DATA / 'masks_dsal' / f'{m}.png',
           'dsal_fg': lambda m: DATA / 'masks_dsal' / f'{m}_fg.png'}


def gt_mask(r):
    w, h = r['w'], r['h']
    if r.get('all'):
        return np.ones((h, w), bool)
    im = Image.new('L', (w, h), 0); d = ImageDraw.Draw(im)
    for p in r['polys']:                       # same order and add/subtract rule as the page
        d.polygon([(x * w, y * h) for x, y in p['pts']], fill=255 if p['op'] == 'add' else 0)
    return np.asarray(im) > 127


def pred_mask(path, size):
    if not path.exists():
        return None
    return np.asarray(Image.open(path).convert('L').resize(size, Image.NEAREST)) > 127


def scores(g, p):
    inter, union = (g & p).sum(), (g | p).sum()
    return (inter / union if union else 1.0), (2 * inter / (g.sum() + p.sum()) if g.sum() + p.sum() else 1.0)


def summary(df, by):
    rows = []
    for key, g in df.groupby(by):
        cov = g.iou.notna()
        c = g[cov]
        rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)), n=len(g), coverage=100 * cov.mean(),
                         iou_mean=c.iou.mean(), iou_median=c.iou.median(), dice_mean=c.dice.mean(),
                         good=100 * (c.iou >= 0.8).mean() if len(c) else np.nan,
                         wrong=100 * (c.iou < 0.5).mean() if len(c) else np.nan))
    return pd.DataFrame(rows).round({'coverage': 1, 'good': 1, 'wrong': 1, 'iou_mean': 3, 'iou_median': 3, 'dice_mean': 3})


def main():
    lab_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'labels.json'
    labels = json.loads(lab_path.read_text())
    lab_ok = pd.read_csv(DATA / 'masks' / 'index.csv', dtype={'md5': str}).drop_duplicates('md5', keep='last').set_index('md5').ok
    rows = []
    n_skip = 0
    for md5, r in labels.items():
        if r.get('none') or not (r.get('polys') or r.get('all')):
            n_skip += 1; continue
        g = gt_mask(r)
        for name, f in METHODS.items():
            if name == 'lab' and r['source'] != 'plantvillage':
                continue
            p = pred_mask(f(md5), (r['w'], r['h']))
            if name == 'lab' and not lab_ok.get(md5, False):
                p = None
            iou, dice = scores(g, p) if p is not None else (np.nan, np.nan)
            rows.append(dict(md5=md5, source=r['source'], label=r['label'], method=name, unsure=bool(r.get('unsure')),
                             gt_area=g.mean(), iou=iou, dice=dice))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / 'per_image.csv', index=False)

    by_src = summary(df, ['method', 'source'])
    by_cls = summary(df[df.method != 'dsal'], ['source', 'label', 'method'])
    md = [f'# Leaf masks vs hand-drawn masks\n', f'{df.md5.nunique()} labelled images ({n_skip} skipped: no usable leaf or not labelled), '
          f'{int(df.drop_duplicates("md5").unsure.sum())} marked unsure.\n',
          'coverage = % of images with a mask; IoU/dice over covered images; good = IoU >= 0.8, wrong = IoU < 0.5 (% of covered).\n',
          '## Per source\n', by_src.to_markdown(index=False), '\n## Per class (lab and dsal_fg)\n', by_cls.to_markdown(index=False)]

    # does DSAL's own quality data predict IoU? (to pick a reject rule without labels)
    dsal = pd.read_csv(DATA / 'masks_dsal' / 'index.csv', dtype={'md5': str}).drop_duplicates('md5', keep='last')
    dsal['green_gap'] = dsal.green_in - dsal.green_out
    dsal['depth_gap'] = dsal.depth_in - dsal.depth_out
    jj = df[(df.method == 'dsal_fg') & df.iou.notna()].drop(columns=['dice', 'source', 'label']).merge(dsal, on='md5')
    if len(jj) >= 10:
        cols = ['dice', 'green_gap', 'depth_gap', 'area', 'fg_area', 'n_near', 'n_cand']   # dice = DSAL's own score
        corr = {c: jj[c].corr(jj.iou, method='spearman') for c in cols if c in jj}
        md += ['\n## Do DSAL quality numbers predict IoU? (Spearman, dsal_fg, field + PV)\n',
               pd.Series(corr, name='spearman_vs_iou').round(2).to_frame().to_markdown()]
        for thr in [0, 10, 20, 40]:
            k = jj[jj.green_gap > thr]
            md.append(f'\n- keep green_gap > {thr}: {100 * len(k) / len(jj):.0f}% kept, mean IoU {k.iou.mean():.3f}, '
                      f'wrong {100 * (k.iou < 0.5).mean():.1f}%')
    (OUT / 'report.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
