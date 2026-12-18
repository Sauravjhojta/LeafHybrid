#!/usr/bin/env python
"""Sensitivity check for the label merge PlantCity "tomato_leaf_curl" -> Tomato__yellow_leaf_curl_virus (TYLCV).

For the PlantCity-target splits (PV+PD -> PC, PV -> PC, PD -> PC) the models never see PlantCity images, so
separating leaf curl would not change training: the leaf-curl images would simply become an unseen class and leave
the test set. Dropping them from the saved predictions therefore gives the exact "separated" scores, at no GPU cost.

Metrics follow vit_baselines.scores(): macro-F1 / balanced accuracy over the classes present in the test set.
Only predictions scored on the current test set are used (runs still waiting for re-evaluation are listed as pending).

    python sensitivity_leafcurl.py      # -> results/comparison/sensitivity_leafcurl__*.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

HERE = Path(__file__).resolve().parent
LEAF_CURL = 'tomato_leaf_curl'          # PlantCity folder name (orig_class)
TYLCV = 'Tomato__yellow_leaf_curl_virus'
SPLITS = {'split_lodo_plantcity': 'PV+PD -> PlantCity',
          'split_xfer_plantvillage_to_plantcity': 'PV -> PlantCity',
          'split_xfer_plantdoc_to_plantcity': 'PD -> PlantCity'}


def metrics(d):
    present = sorted(d.label.unique())
    rec = recall_score(d.label, d.pred, labels=present, average=None, zero_division=0)
    return {'acc': accuracy_score(d.label, d.pred),
            'macro_f1': f1_score(d.label, d.pred, labels=present, average='macro', zero_division=0),
            'balanced_acc': float(np.mean(rec)), 'n_test': len(d), 'n_classes': len(present)}


def main():
    man = pd.read_csv(HERE / 'data' / 'manifest_master.csv', low_memory=False)
    folds = json.load(open(HERE / 'data' / 'folds.json'))
    current = {}
    for s in SPLITS:
        te = man[man[s] == 'test']
        current[s] = set(te.img_path[te.label.isin(set(folds[s]['classes']))])

    rows, pending = [], []
    for f in sorted((HERE / 'results').glob('*/preds/*.csv')):
        if 'smoke' in f.parts:
            continue
        model, split, seed = f.stem.split('__')
        if split not in SPLITS:
            continue
        p = pd.read_csv(f)
        if set(p.img_path) != current[split]:
            pending.append(f.stem); continue
        lc = (p.source == 'plantcity') & (p.orig_class == LEAF_CURL)
        a, b = metrics(p), metrics(p[~lc])
        rows.append({'model': model, 'split': SPLITS[split], 'seed': int(seed[1:]),
                     'leaf_curl_images': int(lc.sum()), 'leaf_curl_recall_as_TYLCV': float((p.pred[lc] == TYLCV).mean()),
                     **{f'{k}_merged': v for k, v in a.items()}, **{f'{k}_separated': v for k, v in b.items()}})
    if not rows:
        print('no up-to-date predictions yet'); return
    r = pd.DataFrame(rows)
    for k in ['acc', 'macro_f1', 'balanced_acc']:
        r[f'{k}_change_pp'] = (r[f'{k}_separated'] - r[f'{k}_merged']) * 100
    out = HERE / 'results' / 'comparison'
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / 'sensitivity_leafcurl__runs.csv', index=False)

    g = r.groupby(['model', 'split'])
    tab = pd.DataFrame({
        'seeds': g.seed.nunique(),
        'macro-F1 merged %': g.macro_f1_merged.mean() * 100, 'macro-F1 separated %': g.macro_f1_separated.mean() * 100,
        'macro-F1 change (pp)': g.macro_f1_change_pp.mean(),
        'acc merged %': g.acc_merged.mean() * 100, 'acc separated %': g.acc_separated.mean() * 100,
        'acc change (pp)': g.acc_change_pp.mean(),
        'bal-acc change (pp)': g.balanced_acc_change_pp.mean(),
        'leaf curl -> TYLCV recall %': g.leaf_curl_recall_as_TYLCV.mean() * 100}).round(2)
    tab.to_csv(out / 'sensitivity_leafcurl__summary.csv')

    # does the model ranking change? (Spearman rank correlation of macro-F1, merged vs separated, per split)
    rank = {}
    for s, d in tab.groupby(level='split'):
        if len(d) > 2:
            rank[s] = d['macro-F1 merged %'].rank().corr(d['macro-F1 separated %'].rank())
    with pd.option_context('display.width', 250, 'display.max_columns', 20):
        print(tab)
    print('\nlargest absolute change (pp): macro-F1 %.2f | accuracy %.2f | balanced acc %.2f' % (
        r.macro_f1_change_pp.abs().max(), r.acc_change_pp.abs().max(), r.balanced_acc_change_pp.abs().max()))
    print('model ranking by macro-F1, merged vs separated (Spearman):', {k: round(v, 3) for k, v in rank.items()})
    if pending:
        print(f'\n{len(pending)} run(s) not yet re-evaluated on the current test set (skipped): ' + ', '.join(pending[:6]) + (' ...' if len(pending) > 6 else ''))
    print(f'\nwritten: {out / "sensitivity_leafcurl__summary.csv"}, sensitivity_leafcurl__runs.csv')


if __name__ == '__main__':
    main()
