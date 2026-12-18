"""Every cell of the paper's result tables recomputed with verify/check_value.py (independent of the table scripts) and
compared with the table files in paper/tables (2026-12-16)."""
import io, re, sys, contextlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent)); import check_value as C
TAB = Path(__file__).resolve().parent.parent / 'paper' / 'tables'
F = 'LeafHybrid-11M-B-LESCROP'; bad = []; n = [0]; cells = []
num = lambda s: [float(x.replace('−', '-')) for x in re.findall(r'[-+−]?\d+\.?\d*(?:\\cdot10\^\{-?\d+\})?'.replace(r'(?:\\cdot10\^\{-?\d+\})?', ''), s)]
def same(label, paper, mine, tol):
    n[0] += 1
    cells.append(dict(table=label.split()[0], cell=label.split(' ', 1)[1], paper=paper, recomputed=round(float(mine), 4), difference=round(float(mine) - paper, 4), match=abs(paper - mine) <= tol))
    if abs(paper - mine) > tol:
        bad.append(f'{label}: paper {paper} vs recomputed {mine:.4f}')
def stats_(m):
    d = C.load(m); g = d.groupby('kind').test_macro_f1.mean() * 100; x = d[d.kind != 'indomain']
    return dict(params=d.params_M.iloc[0], ind=g.get('indomain'), lodo=g.get('lodo'), xfer=g.get('xfer'), cross=x.test_macro_f1.mean() * 100)
def cmp(a, b, kinds=('lodo', 'xfer')):
    A, B = C.load(a), C.load(b); k = ['split_column', 'seed']
    m = A[A.kind.isin(kinds)][k + ['test_macro_f1']].merge(B[k + ['test_macro_f1']], on=k)
    s = ((m.test_macro_f1_x - m.test_macro_f1_y) * 100).groupby(m.split_column).mean()
    se = s.std(ddof=1) / np.sqrt(len(s)); h = stats.t.ppf(0.975, len(s) - 1) * se
    return dict(mean=s.mean(), lo=s.mean() - h, hi=s.mean() + h, wins=int((s > 0).sum()), p=stats.ttest_1samp(s, 0).pvalue)
def pval(cell):
    m = re.search(r'([\d.]+)\\cdot10\^\{(-?\d+)\}', cell)
    return float(m.group(1)) * 10 ** int(m.group(2)) if m else float(re.sub(r'[^\d.]', '', cell) or 'nan')
def ptol(p):   # paper prints 3 decimals (2 in the alternatives table), or 2 significant digits in scientific notation
    return max(0.0051, abs(p) * 0.06) if p > 0.01 else max(0.0006, abs(p) * 0.06)
# ---------------- main table
NAME = {'MobileViT-S': 'MobileViT-S', 'DeiT-Ti': 'DeiT-Ti', 'Swin-T': 'Swin-T', 'MaxViT-T': 'MaxViT-T', 'ViT-B/16': 'ViT-B16',
        'CLIP ViT-B/16': 'CLIP-ViT-B16', 'BEiT-B/16': 'BEiT-B', 'TinyViT-11M': 'TinyViT-11M', 'DINOv2-B/14, frozen (linear probe)': 'DINOv2-B-PROBE',
        'DINOv2-B/14, LoRA ($r{=}8$)': 'DINOv2-B-LORA', 'EfficientNet-B0': 'EfficientNet-B0-BGF-V3', 'ResNet-18': 'ResNet18-BGF-V3',
        'EfficientFormerV2-S2': 'EffFormerV2-S2-BGF-V3', 'TinyViT-5M': 'TinyViT-5M-BGF-V3', 'TinyViT-11M (our backbone)': 'TinyViT-11M-BGF-V3',
        '\\textbf{\\ours{} (final)}': F, '\\ours{} without leaf head': 'LeafHybrid-11M-NOLEAF-LESCROP', '\\ours{}-Minimal': 'LeafHybrid-11M-MINIMAL'}
group = None
for line in (TAB / 'main.tex').read_text().splitlines():
    if 'multicolumn' in line:
        group = 'recipe' if 'recipe' in line else 'std'; continue
    if '&' not in line:
        continue
    c = [x.strip() for x in line.rstrip('\\ ').split('&')]
    nm = c[0]
    m = NAME.get(nm) or {('DeiT-S', 'std'): 'DeiT-S', ('DeiT-S', 'recipe'): 'DeiT-S-BGF-V3', ('Swin-B', 'std'): 'Swin-B',
                         ('Swin-B', 'recipe'): 'Swin-B-BGF-V3', ('DINOv2-B/14', 'std'): 'DINOv2-ViT-B14', ('DINOv2-B/14', 'recipe'): 'DINOv2-B-BGF-V3'}.get((nm, group))
    if m is None:
        bad.append(f'main: unmapped row {nm}'); continue
    s = stats_(m); v = lambda i: float(re.sub(r'[^\d.\-]', '', c[i]))
    same(f'main {nm} params', v(1), s['params'], 0.051); same(f'main {nm} in-domain', v(3), s['ind'], 0.051)
    same(f'main {nm} LODO', v(4), s['lodo'], 0.051); same(f'main {nm} transfer', v(5), s['xfer'], 0.051); same(f'main {nm} cross', v(6), s['cross'], 0.051)
    if m != F:
        r = cmp(F, m); same(f'main {nm} delta', float(re.sub(r'[^\d.\-+]', '', c[7].split('$^')[0])), r['mean'], 0.0051)
        same(f'main {nm} wins', float(c[8].split('/')[0]), r['wins'], 0); same(f'main {nm} p', pval(c[9]), r['p'], ptol(r['p']))
print(f'main table: {n[0]} cells checked')
k0 = n[0]
# ---------------- recipe and ablation tables (rows in table order)
RECIPE = [('TinyViT-11M-BG', 'TinyViT-11M'), ('TinyViT-11M-BG-BNF', 'TinyViT-11M-BG'), ('TinyViT-11M-BG-BNF-DP0', 'TinyViT-11M-BG-BNF'),
          ('TinyViT-11M-BGF-V3', 'TinyViT-11M-BG-BNF-DP0'), ('TinyViT-11M-BGF-V3', 'TinyViT-11M'), ('TinyViT-11M-FIX', 'TinyViT-11M'),
          ('TinyViT-11M-FIX-AUG', 'TinyViT-11M-FIX'), ('TinyViT-11M-BGF-V3', 'TinyViT-11M-FIX-AUG'), ('DeiT-S-AUG', 'DeiT-S'), ('DeiT-S-BGO', 'DeiT-S'),
          ('DeiT-S-BG', 'DeiT-S'), ('DeiT-S-BGF-V3', 'DeiT-S-BG'), ('DeiT-S-BGF-V3', 'DeiT-S'), ('TinyViT-11M-BGF-V3', 'TinyViT-11M-BGF-V3-FLAT')]
ABL = [('LeafHybrid-11M', 'TinyViT-11M-BGF-V3'), ('LeafHybrid-11M-FD', 'LeafHybrid-11M'), ('LeafHybrid-11M-FD-MIXSTYLE', 'LeafHybrid-11M-FD'),
       ('LeafHybrid-11M-B-LESION', 'LeafHybrid-11M-FD-MIXSTYLE'), (F, 'LeafHybrid-11M-B-LESION'), ('LeafHybrid-11M-B-CROP', F),
       ('LeafHybrid-11M-B-LESION', F), ('LeafHybrid-11M-FD-MIXSTYLE', F), ('LeafHybrid-11M-FD-LESION', 'LeafHybrid-11M-B-LESION'),
       ('LeafHybrid-11M-noMS', 'LeafHybrid-11M'), ('LeafHybrid-11M-noLeaf', 'LeafHybrid-11M'), ('TinyViT-11M-BGF-V3', F)]
for tab, pairs in (('recipe', RECIPE), ('ablation', ABL)):
    rows = [l for l in (TAB / f'{tab}.tex').read_text().splitlines() if '&' in l and 'multicolumn' not in l]
    if len(rows) != len(pairs):
        bad.append(f'{tab}: {len(rows)} rows vs {len(pairs)} pairs'); continue
    for l, (a, b) in zip(rows, pairs):
        c = [x.strip() for x in l.rstrip('\\ ').split('&')]; nm = re.sub(r'\\\w+\{|\}|\\quad|\\', '', c[0])[:40]
        f = lambda s: float(re.sub(r'[^\d.\-+]', '', s.split('$^')[0]))
        r = cmp(a, b); rl = cmp(a, b, ('lodo',)); rx = cmp(a, b, ('xfer',))
        same(f'{tab} {nm} dLODO', f(c[2]), rl['mean'], 0.0051); same(f'{tab} {nm} dTransfer', f(c[3]), rx['mean'], 0.0051)
        same(f'{tab} {nm} dCross', f(c[4]), r['mean'], 0.0051)
        lo, hi = [float(x) for x in re.findall(r'[-+]\d+\.\d', c[5])]; same(f'{tab} {nm} CI low', lo, r['lo'], 0.051); same(f'{tab} {nm} CI high', hi, r['hi'], 0.051)
        same(f'{tab} {nm} wins', float(c[6].split('/')[0]), r['wins'], 0); same(f'{tab} {nm} p', pval(c[7]), r['p'], ptol(r['p']))
        if c[8] != '--':
            ind42 = lambda m: (lambda d: d[(d.kind == 'indomain') & (d.seed == 42)].test_macro_f1.mean() * 100)(C.load(m))   # protocol: in-domain = seed 42
            di = ind42(a) - ind42(b); same(f'{tab} {nm} dIn-domain', f(c[8]), di, 0.051)
print(f'recipe + ablation tables: {n[0] - k0} cells checked'); k0 = n[0]
# ---------------- alternatives table
ALT = [(None, F), ('LeafHybrid-11M-HILEAD', F), ('LeafHybrid-11M-B-LESION', F), ('LeafHybrid-11M-ABMIL', F), ('LeafHybrid-11M-CAMPOOL', F),
       ('LeafHybrid-11M-UNET', F), ('LeafHybrid-11M-MINIMAL', F), ('LeafHybrid-11M-PLANT', F)]
rows = [l for l in (TAB / 'alts.tex').read_text().splitlines() if '&' in l]
for l, (a, b) in zip(rows[:len(ALT)], ALT):
    c = [x.strip() for x in l.rstrip('\\ ').split('&')]
    if a is None:
        same('alts final cross', float(c[1]), stats_(F)['cross'], 0.051); continue
    r = cmp(a, b); same(f'alts {a} cross', float(c[1]), stats_(a)['cross'], 0.051)
    same(f'alts {a} delta', float(re.sub(r'[^\d.\-+]', '', c[2].split('^')[0])), r['mean'], 0.0051)
    same(f'alts {a} wins', float(c[3].split('/')[0]), r['wins'], 0); same(f'alts {a} p', pval(c[4]), r['p'], ptol(r['p']))
for l, pairs in zip(rows[len(ALT):], [(('TinyViT-11M-BGF-V3-RHO02', 'TinyViT-11M-BGF-V3'), ('TinyViT-11M-BGF-V3-RHO06', 'TinyViT-11M-BGF-V3')),
                                      (('LeafHybrid-11M-TAU25', F), ('LeafHybrid-11M-TAU10', F)), (('LeafHybrid-11M-LAM025', F), ('LeafHybrid-11M-LAM1', F))]):
    c = [x.strip() for x in l.rstrip('\\ ').split('&')]
    for i, (a, b) in enumerate(pairs):
        r = cmp(a, b); part = lambda j: c[j].split('/')[i] if j != 3 else c[j].split(' / ')[i]
        same(f'alts {a} cross', float(re.sub(r'[^\d.]', '', part(1))), stats_(a)['cross'], 0.051)
        same(f'alts {a} delta', float(re.sub(r'[^\d.\-+]', '', part(2))), r['mean'], 0.0051)
        same(f'alts {a} wins', float(part(3).split('/')[0]), r['wins'], 0); same(f'alts {a} p', float(re.sub(r'[^\d.]', '', part(4))), r['p'], ptol(r['p']))
print(f'alternatives table: {n[0] - k0} cells checked')
out = Path(__file__).resolve().parent.parent / 'results' / 'provenance' / 'tables_vs_independent.csv'
pd.DataFrame(cells).to_csv(out, index=False); print(f'per-cell file: {out}')
print(f'\nTOTAL {n[0]} cells checked, {len(bad)} mismatches'); print('\n'.join(bad))
