"""Split-level paired comparisons for the review-round-4 experiments (HiLeaD baseline, pooling baselines, U-Net masks,
sensitivity of rho / tau / lambda). Same test as everywhere: per split, mean paired difference over the shared seeds; one-sample
t-test and Wilcoxon over the cross-dataset split means. Usage: python external/review4_stats.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
HERE = Path(__file__).resolve().parent.parent
FINAL, BASE = 'LeafHybrid-11M-B-LESCROP', 'TinyViT-11M-BGF-V3'
PAIRS = [('LeafHybrid-11M-HILEAD', FINAL, 'HiLeaD per-crop heads, hard routing vs our factorized head'),
         ('LeafHybrid-11M-B-LESION', FINAL, 'flat head (no crop head) vs our factorized head'),
         ('LeafHybrid-11M-ABMIL', FINAL, 'attention-MIL pooling vs lesion pooling'),
         ('LeafHybrid-11M-CAMPOOL', FINAL, 'CAM-weighted pooling vs lesion pooling'),
         ('LeafHybrid-11M-UNET', FINAL, 'U-Net field masks vs learned-selection masks'),
         ('TinyViT-11M-BGF-V3-RHO02', BASE, 'swap rate 0.2 vs 0.4'), ('TinyViT-11M-BGF-V3-RHO06', BASE, 'swap rate 0.6 vs 0.4'),
         ('LeafHybrid-11M-TAU25', FINAL, 'tau 2.5 vs 5'), ('LeafHybrid-11M-TAU10', FINAL, 'tau 10 vs 5'),
         ('LeafHybrid-11M-LAM025', FINAL, 'lambda 0.25 vs 0.5'), ('LeafHybrid-11M-LAM1', FINAL, 'lambda 1.0 vs 0.5')]


def load(m):
    f = HERE / 'results' / m / f'results_{m}.csv'
    if not f.exists():
        return None
    d = pd.read_csv(f); d['kind'] = d.split_column.str.split('_').str[1]
    return d.set_index(['split_column', 'seed'])


rows = []
for a, b, what in PAIRS:
    A, B = load(a), load(b)
    if A is None or B is None:
        print(f'{a}: no results yet'); continue
    d = (A.test_macro_f1 - B.test_macro_f1).dropna() * 100
    cross = d[[not s.startswith('split_indomain') for s in d.index.get_level_values(0)]]
    sm = cross.groupby(level=0).mean()
    ind = d[[s.startswith('split_indomain') for s in d.index.get_level_values(0)]]
    t = stats.ttest_1samp(sm, 0).pvalue if len(sm) > 1 else np.nan
    w = stats.wilcoxon(sm).pvalue if len(sm) > 5 else np.nan
    mean_a = A.loc[cross.index].test_macro_f1.mean() * 100
    rows.append(dict(model=a, what=what, runs=len(cross), splits=len(sm), cross=round(mean_a, 2), delta=round(sm.mean(), 2),
                     ci95=f'[{sm.mean() - stats.t.ppf(.975, len(sm) - 1) * sm.std(ddof=1) / np.sqrt(len(sm)):.2f}, '
                          f'{sm.mean() + stats.t.ppf(.975, len(sm) - 1) * sm.std(ddof=1) / np.sqrt(len(sm)):.2f}]' if len(sm) > 1 else '',
                     better=f'{int((sm > 0).sum())}/{len(sm)}', p=t, wilcoxon=w, d_indomain=round(ind.mean(), 2) if len(ind) else np.nan))
r = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(r.to_string(index=False))
r.to_csv(HERE / 'results' / 'external' / 'review4_stats.csv', index=False)
