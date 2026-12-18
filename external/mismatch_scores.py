"""Cross-dataset scores with and without the classes whose pictures differ between datasets (label/concept mismatch,
see results/external/class_sheets/). Test images of the dropped classes are removed; a prediction INTO a dropped class
still counts as an error. Usage: python external/mismatch_scores.py [MODEL,...]"""
import glob, sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score
HERE = Path(__file__).resolve().parent.parent
DROP = ['Tomato__yellow_leaf_curl_virus', 'Tomato__spider_mites', 'Corn__gray_leaf_spot']
MODELS = (sys.argv[1].split(',') if len(sys.argv) > 1 else
          ['PlantXViT', 'DeiT-S', 'DeiT-S-BGF-V3', 'DINOv2-ViT-B14', 'TinyViT-11M-BGF-V3', 'LeafHybrid-11M'])
rows = []
for m in MODELS:
    for f in sorted(glob.glob(str(HERE / 'results' / m / 'preds' / f'{m}__split_*__s*.csv'))):
        split, seed = Path(f).stem.split('__')[1], int(Path(f).stem.split('__s')[-1])
        kind = 'lodo' if 'lodo' in split else 'xfer' if 'xfer' in split else 'indomain'
        d = pd.read_csv(f)
        def sc(x):
            lab = sorted(x.label.unique())
            return accuracy_score(x.label, x.pred) * 100, f1_score(x.label, x.pred, labels=lab, average='macro', zero_division=0) * 100
        k = d[~d.label.isin(DROP)]
        a, f1 = sc(d); a2, f2 = sc(k)
        rows.append(dict(model=m, split=split, kind=kind, seed=seed, n=len(d), n_kept=len(k), acc=a, f1=f1, acc_kept=a2, f1_kept=f2,
                         recall_dropped=(d[d.label.isin(DROP)].label == d[d.label.isin(DROP)].pred).mean() * 100 if len(k) < len(d) else float('nan')))
r = pd.DataFrame(rows)
(HERE / 'results' / 'external').mkdir(exist_ok=True)
r.to_csv(HERE / 'results' / 'external' / 'mismatch_scores.csv', index=False)
t = r.groupby(['model', 'kind'])[['f1', 'f1_kept', 'acc', 'acc_kept', 'recall_dropped']].mean().round(1).unstack('kind')
print(t.reindex(MODELS).to_string())
x = r[r.kind != 'indomain'].groupby(['model', 'split'])[['n', 'n_kept', 'acc', 'acc_kept', 'f1', 'f1_kept', 'recall_dropped']].mean().round(1)
print(x.loc[[m for m in ['TinyViT-11M-BGF-V3'] if m in MODELS]].to_string())
