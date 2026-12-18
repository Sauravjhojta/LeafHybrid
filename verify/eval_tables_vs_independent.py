"""Every cell of the paper's evaluation tables (PlantWild, Field-PV, calibration + corruption, lesion localization, explanation,
phone) recomputed from the raw evaluation files with plain pandas, independent of make_ieee_assets.py, and compared with the
table files in paper/tables (2026-12-16). Per-cell output: results/provenance/eval_tables_vs_independent.csv"""
import re
from pathlib import Path
import numpy as np, pandas as pd
VC = Path(__file__).resolve().parent.parent; EXT = VC / 'results' / 'external'; TAB = VC / 'paper' / 'tables'
F = 'LeafHybrid-11M-B-LESCROP'; cells = []
def same(table, cell, paper, mine, tol):
    cells.append(dict(table=table, cell=cell, paper=paper, recomputed=round(float(mine), 4), difference=round(float(mine) - paper, 4),
                      match=bool(abs(paper - mine) <= tol)))
def rows(name):
    out = []
    for l in (TAB / f'{name}.tex').read_text().splitlines():
        if '&' in l:
            out.append([x.strip() for x in l.rstrip().rstrip('\\').split('&')])
    return out
def val(s):
    s = re.sub(r'\\textbf\{|\}|\$|\^\{?\*\}?|\\,', '', s); m = re.search(r'[-+]?\d+\.?\d*', s); return float(m.group()) if m else None
D1, D2, D3 = 0.051, 0.0051, 0.00051     # half a unit in the last printed decimal (1, 2 or 3 decimals)
# ---------------- PlantWild: mean of the 9 held-out checkpoints, per held-out dataset (3 seeds), final minus model per held-out dataset
w = pd.concat([pd.read_csv(EXT / f) for f in ['plantwild.csv', 'plantwild_round2.csv', 'plantwild_minimal.csv', 'plantwild_kd.csv', 'plantwild_plant.csv']])
w = w.drop_duplicates(['model', 'split', 'seed'], keep='last')      # later evaluation files replace earlier ones for the same checkpoint
PW = {'Swin-B + recipe': 'Swin-B-BGF-V3', 'DINOv2-B/14 + recipe': 'DINOv2-B-BGF-V3', 'Swin-B': 'Swin-B', 'DINOv2-B/14': 'DINOv2-ViT-B14',
      'DINOv2-B/14, LoRA ($r{=}8$)': 'DINOv2-B-LORA', 'BEiT-B/16': 'BEiT-B', 'ViT-B/16': 'ViT-B16', 'CLIP ViT-B/16': 'CLIP-ViT-B16',
      'DINOv2-B/14, frozen (linear probe)': 'DINOv2-B-PROBE', 'DeiT-S': 'DeiT-S', 'TinyViT-11M': 'TinyViT-11M', 'DeiT-S + recipe': 'DeiT-S-BGF-V3',
      'TinyViT-11M + recipe': 'TinyViT-11M-BGF-V3', '\\quad lesion blocks only': 'LeafHybrid-11M-noLeaf', '\\quad leaf-aware head only': 'LeafHybrid-11M-noMS',
      '\\ours{}, first version': 'LeafHybrid-11M', '\\quad + branch dropout, MixStyle, lesion pooling': 'LeafHybrid-11M-B-LESION', '\\quad + branch dropout, MixStyle, crop head': 'LeafHybrid-11M-B-CROP',
      '\\textbf{\\ours{} (final)}': F, '\\ours{} without leaf head': 'LeafHybrid-11M-NOLEAF-LESCROP', '\\ours{}-Minimal': 'LeafHybrid-11M-MINIMAL',
      '\\ours{}, distilled': 'LeafHybrid-11M-KD-DINO', '\\ours{}, whole-plant masks': 'LeafHybrid-11M-PLANT'}
fin = w[w.model == F].set_index(['split', 'seed']).macro_f1
for c in rows('plantwild'):
    m = PW[c[0]]; d = w[w.model == m]; per = d.groupby('split').macro_f1.mean()
    same('plantwild', f'{m} mean (n={len(d)})', val(c[1]), d.macro_f1.mean(), D1)
    for i, s in zip((2, 3, 4), ('split_lodo_plantvillage', 'split_lodo_plantcity', 'split_lodo_plantdoc')):
        same('plantwild', f'{m} {s}', val(c[i]), per[s], D1)
    if m != F:
        diff = (fin - d.set_index(['split', 'seed']).macro_f1).dropna().groupby(level=0).mean()
        same('plantwild', f'{m} final minus model', val(c[5]), diff.mean(), D2)
        same('plantwild', f'{m} held-out datasets where final better', val(c[6].split('/')[0]), (diff > 0).sum(), 0)
# ---------------- Field-PV
FP = {'TinyViT-11M + recipe': 'TinyViT-11M-BGF-V3', '\\ours{} (final)': F}
for c in rows('fieldpv'):
    m = FP[c[0]]; d = pd.read_csv(VC / 'results_fieldpv' / m / f'results_{m}.csv')
    same('fieldpv', f'{m} params', val(c[1]), d.params_M.iloc[0], D1); same('fieldpv', f'{m} runs', val(c[2]), len(d), 0)
    a, sd = c[3].split('$\\pm$')
    same('fieldpv', f'{m} accuracy mean', val(a), d.test_acc.mean() * 100, D1); same('fieldpv', f'{m} accuracy sd', val(sd), d.test_acc.std() * 100, D1)
    same('fieldpv', f'{m} macro-F1', val(c[4]), d.test_macro_f1.mean() * 100, D1)
# ---------------- calibration + corruption (trust and trust4 tables)
R = pd.concat([pd.read_csv(EXT / 'final_reliability.csv'), pd.read_csv(EXT / 'final_reliability_large.csv')])
Cc = pd.concat([pd.read_csv(EXT / 'corruption.csv'), pd.read_csv(EXT / 'corruption_large.csv')]); Cc = Cc[Cc.kind == 'lodo']
E = pd.concat([pd.read_csv(VC / 'results' / 'comparison' / 'efficiency.csv').set_index('model'),
               pd.read_csv(VC / 'results' / 'comparison' / 'efficiency_final.csv').set_index('model')])
E = E[~E.index.duplicated(keep='last')]          # the final-model measurements (efficiency_final.csv) replace the older ones
def trust(m):
    r = R[R.model == m]; x, i = r[r.kind != 'indomain'], r[r.kind == 'indomain']
    c = Cc[Cc.model == m]; clean = c[c.corruption == 'clean'].macro_f1.mean(); cor = c[c.corruption != 'clean']
    return dict(ece=x.ece.mean(), ece_in=i.ece.mean(), ece_in_cal=i.ece_cal.mean(), risk=x.risk50.mean() * 100, clean=clean,
                cor=cor.macro_f1.mean(), strong=cor[cor.severity == cor.severity.max()].macro_f1.mean(), kept=cor.macro_f1.mean() / clean * 100)
TR = {'TinyViT-11M, standard': 'TinyViT-11M', 'TinyViT-11M + recipe': 'TinyViT-11M-BGF-V3', '\\ours{}, first version': 'LeafHybrid-11M',
      'DINOv2-B/14': 'DINOv2-ViT-B14', '\\textbf{\\ours{} (final)}': F, '\\ours{}': F, 'DINOv2-B + recipe': 'DINOv2-B-BGF-V3', 'Swin-B + recipe': 'Swin-B-BGF-V3'}
NET = {'TinyViT-11M': 'TinyViT-11M-BGF-V3'}       # same network at test time -> same speed measurement
for tab in ('trust', 'trust4'):
    for c in rows(tab):
        m = TR[c[0]]; t = trust(m); k = 2 if tab == 'trust4' else 1
        if tab == 'trust4':
            same(tab, f'{m} params', val(c[1]), C_ := pd.read_csv(VC / 'results' / m / f'results_{m}.csv').params_M.iloc[0], D1)
        a, b = c[k + 1].split('/')
        for j, (lab, key, tol) in enumerate([('ECE cross', 'ece', D3)]):
            same(tab, f'{m} {lab}', val(c[k]), t[key], tol)
        same(tab, f'{m} ECE in-domain', val(a), t['ece_in'], D3); same(tab, f'{m} ECE in-domain after temperature', val(b), t['ece_in_cal'], D3)
        for j, key in enumerate(['risk', 'clean', 'cor', 'strong', 'kept']):
            same(tab, f'{m} {key}', val(c[k + 2 + j]), t[key], 0.51 if key in ('risk', 'kept') else D1)
        if tab == 'trust':
            e = E.loc[NET.get(m, m)]
            same(tab, f'{m} GMACs', val(c[8]), e.GMACs, D2); same(tab, f'{m} CPU ms', val(c[9]), e.cpu_ms_bs1, 0.51)
            same(tab, f'{m} GPU img/s', val(c[10]), e.gpu_img_per_s_bs128, 0.51)
# ---------------- lesion localization (123 hand-painted photographs, 116 with a leaf mask)
for c, (f, mp) in zip(rows('lesion'), [('', 'lesion_weights'), ('', 'leaf_weights'), ('', 'gradcam_final'), ('', 'gradcam_backbone'),
                                        ('_abmil', 'lesion_weights'), ('_campool', 'lesion_weights')]):
    L = pd.read_csv(EXT / f'lesion_localization{f}.csv'); h = L[(L['masks'] == 'hand') & (L['map'] == mp)]
    same('lesion', f'{mp}{f} on lesion (n={len(h)})', val(c[1]), h.on_lesion.mean(), D1)
    same('lesion', f'{mp}{f} lift (median)', val(c[2]), h.lift.median(), D2); same('lesion', f'{mp}{f} peak on lesion', val(c[3]), h.hit.mean() * 100, 0.51)
# ---------------- explanation: deletion/insertion AUC, AP, IoU/precision/recall at top 10%, Spearman stability
for c, (f, mp) in zip(rows('explain'), [('', 'lesion'), ('', 'leaf'), ('', 'gradcam'), ('', 'random'), ('_abmil', 'lesion'), ('_campool', 'lesion')]):
    fa, lo, st = [pd.read_csv(EXT / f'explain_{k}{f}.csv') for k in ('faith', 'loc', 'stab')]
    fa, lo, st = fa[fa['map'] == mp], lo[lo['map'] == mp], st[st['map'] == mp]
    for i, (lab, x, tol) in enumerate([('deletion AUC', fa.del_auc, D3), ('insertion AUC', fa.ins_auc, D3), ('AP', lo.ap, D2), ('IoU top10', lo.iou_10, D2),
                                       ('precision top10', lo.prec_10, D2), ('recall top10', lo.rec_10, D2), ('Spearman stability', st.spearman, D3)]):
        if c[i + 1] != '--':
            same('explain', f'{mp}{f} {lab} (n={len(x)})', val(c[i + 1]), x.mean(), tol)
# ---------------- phone: sizes and phone timings (median of 100 runs) from the phone log; accuracy from the 9 held-out checkpoints
ph = pd.read_csv(EXT / 'phone_latency.txt', comment='#').set_index(['model', 'threads'])
w8 = pd.read_csv(EXT / 'w8_eval.csv'); i8 = pd.read_csv(EXT / 'int8_deploy.csv'); i8 = i8[i8.split == 'split_lodo_plantdoc']
for c, k in zip(rows('phone'), ['fp32', 'w8', 'fp16', 'int8_static']):
    same('phone', f'{k} MB', val(c[1]), ph.loc[(k, 1), 'size_MB'], D1)
    same('phone', f'{k} 1 thread ms', val(c[2]), ph.loc[(k, 1), 'median_ms'], 0.51); same('phone', f'{k} 4 threads ms', val(c[3]), ph.loc[(k, 4), 'median_ms'], 0.51)
    if k == 'fp32':
        same('phone', 'fp32 macro-F1 (9 checkpoints)', val(c[4]), w8.f1_fp32.mean(), D1)
    if k == 'w8':
        same('phone', 'w8 macro-F1 (9 checkpoints)', val(c[4]), w8.f1_w8.mean(), D1); same('phone', 'w8 agreement %', val(c[5]), w8.agreement.mean(), 0.51)
    if k == 'int8_static':
        same('phone', 'static 8-bit macro-F1 (PlantDoc held out)', val(c[4]), i8.f1_int8.mean(), D1)
        same('phone', 'static 8-bit agreement % (PlantDoc held out)', val(c[5]), i8.agreement.mean(), 0.51)
o = pd.DataFrame(cells); o.to_csv(VC / 'results' / 'provenance' / 'eval_tables_vs_independent.csv', index=False)
for t, g in o.groupby('table', sort=False):
    print(f'{t:10s}: {len(g):3d} cells checked, {(~g.match).sum()} mismatches')
print(f'\nTOTAL {len(o)} cells checked, {(~o.match).sum()} mismatches'); print(o[~o.match].to_string(index=False))
