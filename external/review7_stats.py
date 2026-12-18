"""Reviewer round 7 (2026-12-15): re-analysis of existing runs, no training.

A. Dependence of the nine cross-dataset splits. The nine splits reuse three datasets, so their split means are not
   independent. For each key comparison we report, besides the paper's one-sample t-test on the nine split means:
   (1) a crossed random-effects model d_s = mu + u_target(s) + mean_{k in sources(s)} v_k + e_s (REML; variance
       components for the target dataset and the source datasets; GLS estimate of mu with its standard error, tested
       against t with 2 df = three target datasets - 1, the conservative choice);
   (2) the held-out-dataset cluster test: the three split means that share a target dataset are averaged and the three
       cluster means are tested with a one-sample t-test (2 df);
   (3) the sign count per target dataset.
B. Outer-fold score of nested selection. For each held-out dataset T the nested rule picks, among a set of trained
   candidates, the one with the best mean of the six transfer runs between the two other datasets (no image of T);
   its LODO score on T (mean of three seeds) is the outer-fold score. Reported for the head candidates and for the recipe
   candidates, next to the score of the model the paper reports.
C. Equivalence (TOST) of the final model with DINOv2-B and Swin-B trained with the recipe: 90% interval of the mean split
   difference and the smallest margin delta for which equivalence holds at alpha = 0.05.
Output: results/comparison/review7_stats.txt (+ .csv files)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / 'paper')); sys.path.insert(0, str(HERE))
import paperlib as PR

F = 'LeafHybrid-11M-B-LESCROP'
DS = ['plantvillage', 'plantcity', 'plantdoc']
OUT = HERE / 'results' / 'comparison'
LINES = []


def log(s=''):
    print(s); LINES.append(s)


def split_info(col):
    """split column -> (target dataset, list of source datasets)."""
    if col.startswith('split_lodo_'):
        t = col[len('split_lodo_'):]
        return t, [d for d in DS if d != t]
    a, b = col[len('split_xfer_'):].split('_to_')
    return b, [a]


def split_means(a, b):
    A, B = PR.load(a), PR.load(b); k = ['split_column', 'seed']
    m = A[A.kind.isin(['lodo', 'xfer'])][k + ['test_macro_f1']].merge(B[k + ['test_macro_f1']], on=k)
    m['d'] = (m.test_macro_f1_x - m.test_macro_f1_y) * 100
    s = m.groupby('split_column').d.mean()
    return s


def crossed_reml(s):
    y = s.values.astype(float); n = len(y)
    Zt = np.zeros((n, 3)); Zs = np.zeros((n, 3))
    for i, col in enumerate(s.index):
        t, src = split_info(col)
        Zt[i, DS.index(t)] = 1
        for k in src:
            Zs[i, DS.index(k)] = 1 / len(src)
    X = np.ones((n, 1))
    At, As = Zt @ Zt.T, Zs @ Zs.T

    def V(th):
        return np.exp(th[0]) * At + np.exp(th[1]) * As + np.exp(th[2]) * np.eye(n)

    def nll(th):                                   # negative REML log-likelihood
        Vm = V(th); Vi = np.linalg.inv(Vm)
        XtVX = X.T @ Vi @ X; b = np.linalg.solve(XtVX, X.T @ Vi @ y); r = y - X @ b
        return 0.5 * (np.linalg.slogdet(Vm)[1] + np.linalg.slogdet(XtVX)[1] + r @ Vi @ r)

    v0 = np.log(max(y.var(ddof=1), 1e-4) / 3)
    best = None
    for st in ([v0, v0, v0], [v0 - 3, v0 - 3, v0], [v0, -10, v0], [-10, v0, v0], [-10, -10, v0 + 1]):
        r = optimize.minimize(nll, np.array(st), method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-6, fatol=1e-9))
        if best is None or r.fun < best.fun:
            best = r
    Vi = np.linalg.inv(V(best.x)); XtVX = X.T @ Vi @ X
    mu = float(np.linalg.solve(XtVX, X.T @ Vi @ y)[0]); se = float(np.sqrt(np.linalg.inv(XtVX)[0, 0]))
    p = float(2 * stats.t.sf(abs(mu / se), 2))
    var = np.exp(best.x)
    return mu, se, p, var


def cluster_test(s):
    t = pd.Series({c: split_info(c)[0] for c in s.index})
    cm = s.groupby(t).mean()
    p = float(stats.ttest_1samp(cm.values, 0).pvalue) if cm.std(ddof=1) > 0 else np.nan
    return cm, p


COMP = [('TinyViT-11M-BGF-V3', 'TinyViT-11M-FIX-AUG', 'Background swap, isolated (TinyViT-11M)'),
        ('DeiT-S-BGF-V3', 'DeiT-S', 'Whole recipe (DeiT-S)'),
        ('DeiT-S-BGF-V3', 'DeiT-S-BG', 'Field-photo swap (DeiT-S)'),
        ('TinyViT-11M-BGF-V3', 'TinyViT-11M-BGF-V3-FLAT', 'Equalized vs plain swap rate'),
        ('LeafHybrid-11M-B-LESION', 'LeafHybrid-11M-FD-MIXSTYLE', 'Lesion pooling added'),
        (F, 'LeafHybrid-11M-B-LESION', 'Crop head added'),
        (F, 'LeafHybrid-11M-FD-MIXSTYLE', 'Both heads'),
        (F, 'TinyViT-11M-BGF-V3', 'All proposed layers'),
        (F, 'LeafHybrid-11M-ABMIL', 'Lesion pooling vs attention-MIL'),
        (F, 'DINOv2-B-BGF-V3', 'Final vs DINOv2-B + recipe'),
        (F, 'Swin-B-BGF-V3', 'Final vs Swin-B + recipe')]


def part_a():
    log('A. Dependence of the nine cross-dataset splits (macro-F1 points)')
    log(f'{"comparison":42s} {"mean":>6s} {"p(9 splits)":>11s} | {"crossed mu":>10s} {"se":>5s} {"p(2df)":>7s} | '
        f'{"cluster means PV/PC/PD":>24s} {"p(2df)":>7s} | var tgt/src/res')
    rows = []
    for a, b, name in COMP:
        s = split_means(a, b)
        if len(s) < 9:
            log(f'{name:42s} missing runs ({len(s)} splits)'); continue
        p9 = float(stats.ttest_1samp(s.values, 0).pvalue)
        mu, se, pc, var = crossed_reml(s)
        cm, pcl = cluster_test(s)
        cms = '/'.join(f'{cm[d]:+.2f}' for d in DS)
        log(f'{name:42s} {s.mean():+6.2f} {p9:11.2g} | {mu:+10.2f} {se:5.2f} {pc:7.3f} | {cms:>24s} {pcl:7.3f} | '
            f'{var[0]:.2f}/{var[1]:.2f}/{var[2]:.2f}')
        rows.append(dict(comparison=name, a=a, b=b, mean=s.mean(), p_9splits=p9, wins=int((s > 0).sum()),
                         crossed_mu=mu, crossed_se=se, crossed_p_2df=pc, var_target=var[0], var_source=var[1], var_resid=var[2],
                         **{f'cluster_{d}': cm[d] for d in DS}, cluster_p_2df=pcl, cluster_wins=int((cm > 0).sum())))
    pd.DataFrame(rows).to_csv(OUT / 'review7_dependence.csv', index=False)


def lodo(m, T):
    d = PR.load(m); return float(d[d.split_column == f'split_lodo_{T}'].test_macro_f1.mean() * 100)


def inner(m, T):
    o = [d for d in DS if d != T]; sp = [f'split_xfer_{o[0]}_to_{o[1]}', f'split_xfer_{o[1]}_to_{o[0]}']
    d = PR.load(m); return float(d[d.split_column.isin(sp)].test_macro_f1.mean() * 100)


def part_b():
    log('\nB. Outer-fold (held-out dataset) score of nested selection: LODO macro-F1 on T of the candidate that is best on the'
        '\n   six transfer runs between the other two datasets')
    sets = {'head candidates (all with the recipe)': (['TinyViT-11M-BGF-V3', 'LeafHybrid-11M', 'LeafHybrid-11M-FD', 'LeafHybrid-11M-FD-MIXSTYLE',
                                                       'LeafHybrid-11M-B-LESION', 'LeafHybrid-11M-B-CROP', F, 'LeafHybrid-11M-NOLEAF-LESCROP',
                                                       'LeafHybrid-11M-MINIMAL', 'LeafHybrid-11M-ABMIL', 'LeafHybrid-11M-CAMPOOL'], F),
            'recipe candidates (TinyViT-11M)': (['TinyViT-11M', 'TinyViT-11M-BG', 'TinyViT-11M-BG-BNF', 'TinyViT-11M-BG-BNF-DP0',
                                                 'TinyViT-11M-FIX', 'TinyViT-11M-FIX-AUG', 'TinyViT-11M-BGF-V3', 'TinyViT-11M-BGF-V3-FLAT'], 'TinyViT-11M-BGF-V3'),
            'recipe candidates (DeiT-S)': (['DeiT-S', 'DeiT-S-AUG', 'DeiT-S-BGO', 'DeiT-S-BG', 'DeiT-S-BGF-V3'], 'DeiT-S-BGF-V3')}
    rows = []
    for name, (cands, rep) in sets.items():
        cands = [c for c in cands if PR.load(c) is not None and len(PR.load(c)) >= 27]
        log(f'  {name}: {len(cands)} candidates')
        outer, repd, base = [], [], []
        for T in DS:
            sc = {c: inner(c, T) for c in cands}; ch = max(sc, key=sc.get)
            o, r, b0 = lodo(ch, T), lodo(rep, T), lodo(cands[0], T)
            outer.append(o); repd.append(r); base.append(b0)
            log(f'    held out {T:12s}: nested choice {ch:32s} LODO {o:5.1f} | reported model {r:5.1f} | first candidate {cands[0]} {b0:5.1f}')
            rows.append(dict(set=name, held_out=T, nested_choice=ch, outer_lodo=o, reported=rep, reported_lodo=r, first=cands[0], first_lodo=b0))
        log(f'    mean LODO: nested selection {np.mean(outer):.2f} | reported model {np.mean(repd):.2f} | first candidate {np.mean(base):.2f}')
    pd.DataFrame(rows).to_csv(OUT / 'review7_nested_outer.csv', index=False)


def part_c():
    log('\nC. Equivalence (TOST, alpha 0.05) of the final model with the 86M models trained with the recipe')
    for b in ('DINOv2-B-BGF-V3', 'Swin-B-BGF-V3'):
        s = split_means(F, b).values; n = len(s); mu = s.mean(); se = s.std(ddof=1) / np.sqrt(n); q = stats.t.ppf(0.95, n - 1)
        lo, hi = mu - q * se, mu + q * se
        for dlt in (1.0, 1.5, 2.0, 3.0):
            p = max(stats.t.sf((mu + dlt) / se, n - 1), stats.t.cdf((mu - dlt) / se, n - 1))
            log(f'  vs {b:16s} delta {dlt:.1f}: TOST p {p:.3f}')
        log(f'  vs {b:16s} mean {mu:+.2f}, 90% interval [{lo:+.2f}, {hi:+.2f}] -> equivalent within +-{max(abs(lo), abs(hi)):.2f} points (9 splits)')
        cm, _ = cluster_test(split_means(F, b)); c = cm.values; se2 = c.std(ddof=1) / np.sqrt(3); q2 = stats.t.ppf(0.95, 2)
        log(f'  vs {b:16s} held-out-dataset clusters: mean {c.mean():+.2f}, 90% interval [{c.mean() - q2 * se2:+.2f}, {c.mean() + q2 * se2:+.2f}]')


if __name__ == '__main__':
    part_a(); part_b(); part_c()
    (OUT / 'review7_stats.txt').write_text('\n'.join(LINES) + '\n')
