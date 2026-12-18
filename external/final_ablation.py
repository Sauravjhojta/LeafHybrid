"""Single-component ablation of the FINAL LeafHybrid (LeafHybrid-11M-B-LESCROP): each component removed on its own, all other
parts kept. Same statistics as the paper: seeds of a split averaged, paired t-test on the nine cross-dataset split means
(Bonferroni bound 0.05/120), exact Wilcoxon as a check. Writes results/comparison/final_ablation.csv and prints a table.
python external/final_ablation.py"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

R = Path(__file__).resolve().parent.parent / 'results'
F = 'LeafHybrid-11M-B-LESCROP'
ALPHA = 0.05 / 120
CROSS = ['split_lodo_plantvillage', 'split_lodo_plantcity', 'split_lodo_plantdoc', 'split_xfer_plantvillage_to_plantcity',
         'split_xfer_plantvillage_to_plantdoc', 'split_xfer_plantcity_to_plantvillage', 'split_xfer_plantcity_to_plantdoc',
         'split_xfer_plantdoc_to_plantvillage', 'split_xfer_plantdoc_to_plantcity']
ABL = [('Lesion blocks (56² and 28²)', 'LeafHybrid-11M-F-NOMS'),
       ('Leaf scorers / leaf-weighted pooling (leaf head)', 'LeafHybrid-11M-NOLEAF-LESCROP'),
       ('Leaf-mask supervision of the scorers (λ = 0)', 'LeafHybrid-11M-F-LAM0'),
       ('MixStyle', 'LeafHybrid-11M-F-NOMIX'),
       ('Branch dropout of the 14×14 branch', 'LeafHybrid-11M-F-NOFD'),
       ('Lesion-focused pooling (→ leaf-weighted)', 'LeafHybrid-11M-B-CROP'),
       ('Crop→disease head (→ flat classifier)', 'LeafHybrid-11M-B-LESION'),
       ('All proposed layers (→ TinyViT-11M + recipe)', 'TinyViT-11M-BGF-V3')]


def load(m):
    p = R / m / f'results_{m}.csv'
    if not p.exists():
        return None
    d = pd.read_csv(p); d['f1'] = d.test_macro_f1 * 100
    d['kind'] = d.split_column.str.extract(r'split_(indomain|lodo|xfer)')[0]
    return d


def main():
    fin = load(F); rows = []
    for name, m in ABL:
        d = load(m)
        if d is None or len(d) < 30:
            rows.append(dict(component=name, model=m, runs=0 if d is None else len(d))); continue
        a = fin.set_index(['split_column', 'seed']).f1; b = d.set_index(['split_column', 'seed']).f1
        diff = (b - a).dropna(); diff = diff[[s in CROSS for s in diff.index.get_level_values(0)]]
        sm = diff.groupby(level=0).mean()                                    # without − with, per split
        n = len(sm); mu = sm.mean(); se = sm.std(ddof=1) / np.sqrt(n); h = stats.t.ppf(0.975, n - 1) * se
        p = stats.ttest_1samp(sm, 0).pvalue; w = stats.wilcoxon(sm).pvalue
        ind = d[d.kind == 'indomain'].f1.mean() - fin[fin.kind == 'indomain'].f1.mean()
        rows.append(dict(component=name, model=m, runs=len(d), cross_without=d[d.kind != 'indomain'].f1.mean(),
                         delta=mu, ci_lo=mu - h, ci_hi=mu + h, splits_part_helps=int((sm < 0).sum()), n_splits=n, p=p, p_wilcoxon=w,
                         delta_indomain=ind, params_M=d.params_M.iloc[0],
                         verdict='established' if p < ALPHA else ('significant (p<0.05)' if p < 0.05 else 'no significant effect')))
    t = pd.DataFrame(rows); out = R / 'comparison' / 'final_ablation.csv'; t.to_csv(out, index=False)
    print(f"final model {F}: cross-dataset macro-F1 {fin[fin.kind != 'indomain'].f1.mean():.2f}, in-domain {fin[fin.kind == 'indomain'].f1.mean():.2f}")
    with pd.option_context('display.width', 220, 'display.max_columns', 20):
        print(t.round({'cross_without': 2, 'delta': 2, 'ci_lo': 2, 'ci_hi': 2, 'p': 5, 'p_wilcoxon': 4, 'delta_indomain': 2, 'params_M': 3}).to_string(index=False))
    print('written', out)


if __name__ == '__main__':
    main()
