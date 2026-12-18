"""Tables and figures of the IEEE manuscript, generated from the saved run files (never edit the numbers in tables/ by hand).
Usage:  python paper/make_ieee_assets.py
Writes tables/*.tex (table bodies), figures/*.png and tables/numbers.txt (values quoted in the text)."""
import glob, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
VC = HERE.parent   # repository root
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(VC))
import paperlib as PR

TAB = HERE / 'tables'; FIG = HERE / 'figures'; TAB.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
F = 'LeafHybrid-11M-B-LESCROP'
NOLEAF = 'LeafHybrid-11M-NOLEAF-LESCROP'
EXT = VC / 'results' / 'external'
NUM = []
NAME = {'MobileViT-S': 'MobileViT-S', 'DeiT-Ti': 'DeiT-Ti', 'DeiT-S': 'DeiT-S', 'Swin-T': 'Swin-T', 'MaxViT-T': 'MaxViT-T',
        'ViT-B16': 'ViT-B/16', 'CLIP-ViT-B16': 'CLIP ViT-B/16', 'BEiT-B': 'BEiT-B/16', 'Swin-B': 'Swin-B', 'DINOv2-ViT-B14': 'DINOv2-B/14',
        'TinyViT-11M': 'TinyViT-11M', 'TinyViT-5M': 'TinyViT-5M', 'DINOv2-B-PROBE': 'DINOv2-B/14, frozen (linear probe)',
        'DINOv2-B-LORA': 'DINOv2-B/14, LoRA ($r{=}8$)', 'ResNet18-BGF-V3': 'ResNet-18', 'EfficientNet-B0-BGF-V3': 'EfficientNet-B0',
        'EffFormerV2-S2-BGF-V3': 'EfficientFormerV2-S2', 'DeiT-S-BGF-V3': 'DeiT-S', 'TinyViT-5M-BGF-V3': 'TinyViT-5M',
        'TinyViT-11M-BGF-V3': 'TinyViT-11M (our backbone)', F: '\\textbf{\\ours{} (final)}', 'LeafHybrid-11M': '\\ours{}, first version',
        'LeafHybrid-11M-B-LESION': '\\quad + lesion pooling', 'LeafHybrid-11M-B-CROP': '\\quad + crop head',
        'Swin-B-BGF-V3': 'Swin-B', 'DINOv2-B-BGF-V3': 'DINOv2-B/14', NOLEAF: '\\ours{} without leaf head', 'LeafHybrid-11M-MINIMAL': '\\ours{}-Minimal', 'LeafHybrid-11M-KD-DINO': '\\ours{}, distilled', 'LeafHybrid-11M-PLANT': '\\ours{}, whole-plant masks',
        'LeafHybrid-11M-noMS': '\\quad leaf-aware head only', 'LeafHybrid-11M-noLeaf': '\\quad lesion blocks only'}


def write(name, rows):
    (TAB / name).write_text('\n'.join(rows) + '\n')


def fp(p):
    if p != p:
        return '--'
    if p < 0.001:
        m, e = f'{p:.1e}'.split('e')
        return f'${m}\\cdot10^{{{int(e)}}}$'
    return f'{p:.3f}'


def sgn(x, d=2):
    return f'${x:+.{d}f}$'


# ------------------------------------------------------------------ split-level statistics (reviewer round 2)
# The 3 seeds of a split are not independent tests of a model difference. Every comparison therefore averages the paired
# run differences within each split first and tests the split means (9 cross-dataset splits: 3 LODO + 6 transfer):
# a one-sample t-test on the split means (for our balanced design identical to a random-intercept mixed model with split
# as the random effect, with split-1 degrees of freedom) is the primary test; the Wilcoxon signed-rank test on the split
# means is reported as a check (its smallest attainable p with 9 splits is 0.0039). Established: p_t < 0.05 / 28.
# Honest count of comparisons (2026-11-18): 83 configurations on the main protocol - 14 reference models without a parent = 69
# variant-vs-parent tests, + 6 Field-PV variant tests, + ~21 comparisons of Table III, + 4 further comparisons in the text,
# rounded up to K = 100. Update 2026-11-21: + mask-source, distillation, alternative heads and pooling, sensitivity,
# multi-leaf masks and explanation tests -> K = 120. Bonferroni bound 0.05 / 120 = 0.00042.
K_TESTS = 120
ALPHA = 0.05 / K_TESTS
DAG = '$^\\dagger$'


def SP(a, b, kinds=('lodo', 'xfer')):
    from scipy.stats import ttest_1samp, t as tdist
    A, B = PR.load(a), PR.load(b); k = ['split_column', 'seed']
    m = A[A.kind.isin(kinds)][k + ['test_macro_f1']].merge(B[k + ['test_macro_f1']], on=k)
    d = (m.test_macro_f1_x - m.test_macro_f1_y) * 100
    s = d.groupby(m.split_column).mean().values
    n = len(s); mu = float(s.mean()) if n else np.nan
    if n >= 2 and s.std(ddof=1) > 0:
        se = s.std(ddof=1) / np.sqrt(n); h = tdist.ppf(0.975, n - 1) * se; p = float(ttest_1samp(s, 0).pvalue)
    else:
        h, p = np.nan, np.nan
    pw = float(wilcoxon(s).pvalue) if n >= 5 and np.abs(s).sum() > 0 else np.nan
    return dict(mean=mu, lo=mu - h, hi=mu + h, wins=int((s > 0).sum()), n=n, p=p, pw=pw, nruns=len(d))


def done(m, n=30):
    d = PR.load(m)
    return d is not None and len(d) >= n


def eff_table():
    e = pd.read_csv(VC / 'results' / 'comparison' / 'efficiency.csv').set_index('model')
    f = pd.read_csv(VC / 'results' / 'comparison' / 'efficiency_final.csv').set_index('model')
    return pd.concat([e.drop(index=[m for m in f.index if m in e.index]), f])


EFF = eff_table()
for _m, _p, _g in [('LeafHybrid-11M-MINIMAL', 10.693, 2.019), ('LeafHybrid-11M-NOLEAF-LESCROP', 10.742, 2.081)]:
    if _m not in EFF.index:
        EFF.loc[_m, ['params_M', 'GMACs']] = [_p, _g]
# same network at test time (training-only differences)
SAME_NET = {'DINOv2-B-PROBE': 'DINOv2-ViT-B14', 'DINOv2-B-LORA': 'DINOv2-ViT-B14', 'TinyViT-11M': 'TinyViT-11M-BGF-V3', 'TinyViT-5M': 'TinyViT-5M-BGF-V3',
            'DeiT-S-BGF-V3': 'DeiT-S', 'DINOv2-B-BGF-V3': 'DINOv2-ViT-B14', 'Swin-B-BGF-V3': 'Swin-B'}


def gmacs(m):
    base = SAME_NET.get(m, m)
    return f'{EFF.loc[base, "GMACs"]:.2f}' if base in EFF.index else '--'


def ind_mean(m):
    d = PR.load(m)
    return d[(d.kind == 'indomain') & (d.seed == 42)].test_macro_f1.mean() * 100


# ------------------------------------------------------------------ main comparison
def main_table():
    groups = [('Standard fine-tuning', ['MobileViT-S', 'DeiT-Ti', 'DeiT-S', 'Swin-T', 'MaxViT-T', 'ViT-B16', 'CLIP-ViT-B16', 'BEiT-B', 'Swin-B',
                                        'DINOv2-ViT-B14', 'TinyViT-11M']),
              ('Parameter-efficient adaptation of DINOv2-B/14', ['DINOv2-B-PROBE', 'DINOv2-B-LORA']),
              ('Trained with our recipe', ['EfficientNet-B0-BGF-V3', 'ResNet18-BGF-V3', 'EffFormerV2-S2-BGF-V3', 'DeiT-S-BGF-V3',
                                           'TinyViT-5M-BGF-V3', 'TinyViT-11M-BGF-V3', 'Swin-B-BGF-V3', 'DINOv2-B-BGF-V3']),
              ('Proposed', [F, NOLEAF, 'LeafHybrid-11M-MINIMAL'])]
    groups = [(g, [m for m in ms if done(m)]) for g, ms in groups]
    rows = []
    best = {k: max(PR.stats(m)[k] for _, ms in groups for m in ms) for k in ('lodo', 'xfer', 'cross')}
    for g, ms in groups:
        rows.append(f'\\multicolumn{{10}}{{l}}{{\\emph{{{g}}}}} \\\\')
        for m in ms:
            s = PR.stats(m)
            cell = lambda k: (f'\\textbf{{{s[k]:.1f}}}' if abs(s[k] - best[k]) < 1e-9 else f'{s[k]:.1f}')
            if m == F:
                cmp_ = '-- & -- & --'
            else:
                r = SP(F, m); dg = DAG if r["p"] == r["p"] and r["p"] < ALPHA else ''; cmp_ = f'{sgn(r["mean"])}{dg} & {r["wins"]}/{r["n"]} & {fp(r["p"])}'
            rows.append(f'{NAME[m]} & {s["params"]:.1f} & {gmacs(m)} & {s["ind"]:.1f} & {cell("lodo")} & {cell("xfer")} & {cell("cross")} & {cmp_} \\\\')
        if g != 'Proposed':
            rows.append('\\midrule')
    write('main.tex', rows)


# ------------------------------------------------------------------ ablations
def abl_row(a, b, label, removal=False, arch=False):
    x, y = (b, a) if removal else (a, b)
    c = SP(x, y); l_ = SP(x, y, ('lodo',)); t_ = SP(x, y, ('xfer',))
    di = ind_mean(x) - ind_mean(y)
    dp = PR.stats(a)['params'] - PR.stats(b)['params']
    dps = f'{dp:+.2f}' if abs(dp) >= 0.005 else ('$<$0.01' if arch else '0')
    mark = '$^\\dagger$' if c['p'] == c['p'] and c['p'] < ALPHA else ''
    return (f'{label} & {dps} & {sgn(l_["mean"])} & {sgn(t_["mean"])} & {sgn(c["mean"])}{mark} & [${c["lo"]:+.1f}$, ${c["hi"]:+.1f}$] & '
            f'{c["wins"]}/{c["n"]} & {fp(c["p"])} & {"--" if di != di else sgn(di, 1)} \\\\')


def ablation_tables():
    rec = [('\\multicolumn{9}{l}{\\emph{TinyViT-11M, each step vs.\\ the previous one}} \\\\'),
           abl_row('TinyViT-11M-BG', 'TinyViT-11M', 'Strong aug.\\ + lab.\\ background swap'),
           abl_row('TinyViT-11M-BG-BNF', 'TinyViT-11M-BG', '\\quad + frozen BatchNorm statistics'),
           abl_row('TinyViT-11M-BG-BNF-DP0', 'TinyViT-11M-BG-BNF', '\\quad + no stochastic depth'),
           abl_row('TinyViT-11M-BGF-V3', 'TinyViT-11M-BG-BNF-DP0', '\\quad + field-photo background swap'),
           abl_row('TinyViT-11M-BGF-V3', 'TinyViT-11M', '\\textbf{Whole recipe vs.\\ standard}'),
           '\\midrule',
           *(['\\multicolumn{9}{l}{\\emph{TinyViT-11M, fixes first, then the swap (isolation runs)}} \\\\',
              abl_row('TinyViT-11M-FIX', 'TinyViT-11M', 'Fine-tuning fixes only'),
              abl_row('TinyViT-11M-FIX-AUG', 'TinyViT-11M-FIX', '\\quad + strong augmentation'),
              abl_row('TinyViT-11M-BGF-V3', 'TinyViT-11M-FIX-AUG', '\\quad + \\textbf{background swap (lab.\\ + field)}'),
              '\\midrule'] if done('TinyViT-11M-FIX') and done('TinyViT-11M-FIX-AUG') else []),
           '\\multicolumn{9}{l}{\\emph{DeiT-S (second backbone)}} \\\\',
           abl_row('DeiT-S-AUG', 'DeiT-S', 'Strong augmentation alone'),
           abl_row('DeiT-S-BGO', 'DeiT-S', 'Lab.\\ background swap alone'),
           abl_row('DeiT-S-BG', 'DeiT-S', 'Both together'),
           abl_row('DeiT-S-BGF-V3', 'DeiT-S-BG', '\\quad + field-photo background swap'),
           abl_row('DeiT-S-BGF-V3', 'DeiT-S', '\\textbf{Whole recipe vs.\\ standard}'),
           '\\midrule',
           '\\multicolumn{9}{l}{\\emph{Equal swap rate per class (TinyViT-11M + recipe)}} \\\\',
           abl_row('TinyViT-11M-BGF-V3', 'TinyViT-11M-BGF-V3-FLAT', 'Equalized vs.\\ plain swap rate')]
    write('recipe.tex', rec)
    arch = ['\\multicolumn{9}{l}{\\emph{Built up step by step (each row vs.\\ the previous one; all with the recipe)}} \\\\',
            abl_row('LeafHybrid-11M', 'TinyViT-11M-BGF-V3', 'Lesion blocks + two-scale leaf head', arch=True),
            abl_row('LeafHybrid-11M-FD', 'LeafHybrid-11M', '\\quad + branch dropout'),
            abl_row('LeafHybrid-11M-FD-MIXSTYLE', 'LeafHybrid-11M-FD', '\\quad + MixStyle'),
            abl_row('LeafHybrid-11M-B-LESION', 'LeafHybrid-11M-FD-MIXSTYLE', '\\quad + lesion-focused pooling', arch=True),
            abl_row(F, 'LeafHybrid-11M-B-LESION', '\\quad + crop$\\rightarrow$disease head', arch=True),
            '\\midrule',
            '\\multicolumn{9}{l}{\\emph{Removing one part ($\\Delta$ = without $-$ with; negative: the part helps)}} \\\\',
            abl_row(F, 'LeafHybrid-11M-B-CROP', 'Lesion pooling (from final)', removal=True, arch=True),
            abl_row(F, 'LeafHybrid-11M-B-LESION', 'Crop head (from final)', removal=True, arch=True),
            abl_row(F, 'LeafHybrid-11M-FD-MIXSTYLE', 'Both heads (from final)', removal=True, arch=True),
            abl_row('LeafHybrid-11M-B-LESION', 'LeafHybrid-11M-FD-LESION', 'MixStyle (lesion model)', removal=True),
            abl_row('LeafHybrid-11M', 'LeafHybrid-11M-noMS', 'Lesion blocks (first version)', removal=True, arch=True),
            abl_row('LeafHybrid-11M', 'LeafHybrid-11M-noLeaf', 'Leaf-aware head (first version)', removal=True, arch=True),
            abl_row(F, 'TinyViT-11M-BGF-V3', 'All proposed layers (from final)', removal=True, arch=True)]
    write('ablation.tex', arch)
    # additivity numbers
    L = SP('LeafHybrid-11M-B-LESION', 'LeafHybrid-11M-FD-MIXSTYLE')['mean']; C = SP('LeafHybrid-11M-B-CROP', 'LeafHybrid-11M-FD-MIXSTYLE')['mean']
    B = SP(F, 'LeafHybrid-11M-FD-MIXSTYLE')['mean']
    NUM.append(f'additivity: lesion {L:+.2f}, crop {C:+.2f}, sum {L + C:+.2f}, both {B:+.2f}')
    for a, b in [('LeafHybrid-11M-FD-LESION', 'LeafHybrid-11M-FD'), (F, 'LeafHybrid-11M-B-CROP'), (F, 'LeafHybrid-11M-B-LESION'),
                 ('DINOv2-B-LORA', 'DINOv2-ViT-B14'), ('DINOv2-B-PROBE', 'DINOv2-ViT-B14'), ('TinyViT-5M-BGF-V3', 'TinyViT-5M')]:
        r = SP(a, b); NUM.append(f'{a} - {b}: {r["mean"]:+.2f} [{r["lo"]:+.1f},{r["hi"]:+.1f}] {r["wins"]}/{r["n"]} p={r["p"]:.2g}')


# ------------------------------------------------------------------ rejected components
REJ = [('DeiT-S-KD', 'DeiT-S', 'Logit distillation from DINOv2-B', '--'),
       ('DeiT-S-BAL', 'DeiT-S', 'Dataset-balanced sampling', '--'),
       ('DeiT-S-BG-SDPM', 'DeiT-S-BG', 'SDPM losses (prototype + relation)', '\\cite{zhan2025sdpm}'),
       ('DeiT-S-BGF-CENTER', 'DeiT-S-BGF', 'Swap of the center leaf only', '\\cite{terzi2026dsal}'),
       ('TinyViT-11M-BGF-V3-ZS', 'TinyViT-11M-BGF-V3', 'Zoom-out + species head', '\\cite{gui2021towards}'),
       ('TinyViT-11M-BGF-V3-COC', 'TinyViT-11M-BGF-V3', 'Channel-orthogonal loss', '\\cite{gui2021towards}'),
       ('TinyViT-11M-BGF-V3-CMIX', 'TinyViT-11M-BGF-V3', 'Same-crop lesion mixing', '--'),
       ('TinyViT-11M-BGF-V3-DANN', 'TinyViT-11M-BGF-V3', 'Adversarial dataset alignment', '\\cite{ganin2016dann}'),
       ('TinyViT-11M-BGF-V3-P50', 'TinyViT-11M-BGF-V3', 'Leaf-guided token pruning (50\\%)', '\\cite{liang2022evit}'),
       ('LeafHybrid-11M-B-EMA', 'LeafHybrid-11M-FD-MIXSTYLE', 'Weight averaging (EMA)', '--'),
       ('LeafHybrid-11M-F-XSRC', F, 'Real cross-dataset backgrounds', '\\cite{jeon2026bridging}'),
       ('LeafHybrid-11M-F-SWAPCONS', F, 'Swap-consistency loss', '--'),
       ('LeafHybrid-11M-F-LESTRANS', F, 'Lesion transplant', '--'),
       ('LeafHybrid-11M-F-LEAFFDA', F, 'Leaf-only Fourier style transfer', '\\cite{yang2020fda}')]


def rejected_table():
    rows = []
    for a, b, n, src in REJ:
        c = SP(a, b)
        rows.append(f'{n} & {src} & {c["n"]} & {sgn(c["mean"])} & [${c["lo"]:+.1f}$, ${c["hi"]:+.1f}$] & {fp(c["p"])} \\\\')
    write('rejected.tex', rows)


# ------------------------------------------------------------------ per split
def persplit_table():
    ms = ['DINOv2-ViT-B14', 'DINOv2-B-LORA', 'TinyViT-11M-BGF-V3', 'LeafHybrid-11M', 'LeafHybrid-11M-B-LESION', 'LeafHybrid-11M-B-CROP', F]
    G = {m: PR.load(m).groupby('split_column').test_macro_f1.agg(['mean', 'std']) * 100 for m in ms}
    rows = []
    for sp, lab, kind in PR.SPL:
        lab = lab.replace('→', '$\\rightarrow$').replace('+', '+')
        vals = [G[m].loc[sp, 'mean'] if sp in G[m].index else np.nan for m in ms]
        bm = np.nanmax(vals); cells = []
        for m, v in zip(ms, vals):
            s = G[m].loc[sp, 'std'] if sp in G[m].index else np.nan
            t = f'{v:.1f}' + ('' if s != s or kind == 'in-domain' else f'\\,$\\pm$\\,{s:.1f}')
            cells.append(f'\\textbf{{{t}}}' if abs(v - bm) < 1e-9 else t)
        rows.append(f'{lab} & ' + ' & '.join(cells) + ' \\\\')
        if sp in ('split_indomain_plantdoc', 'split_lodo_plantdoc'):
            rows.append('\\midrule')
    write('persplit.tex', rows)


# ------------------------------------------------------------------ external benchmarks
def external_tables():
    rows = []
    for m, lab in [('TinyViT-11M-BGF-V3', 'TinyViT-11M + recipe'), (F, '\\ours{} (final)')]:
        d = pd.read_csv(VC / 'results_fieldpv' / m / f'results_{m}.csv')
        rows.append(f'{lab} & {d.params_M.iloc[0]:.1f} & {len(d)} & {d.test_acc.mean() * 100:.1f}\\,$\\pm$\\,{d.test_acc.std() * 100:.1f} & {d.test_macro_f1.mean() * 100:.1f} \\\\')
    write('fieldpv.tex', rows)
    fv = PR.fpv(F); NUM.append(f'Field-PV final: {fv["mean"]:.1f} +- {fv["sd"]:.1f}, runs {fv["runs"]}, 18-class {fv["a18"]:.1f} vs Gui {fv["gui18"]:.1f}')
    w = pd.read_csv(EXT / 'plantwild.csv'); img = pd.read_csv(EXT / 'plantwild_images.csv')
    if (EXT / 'plantwild_round2.csv').exists():
        w2 = pd.read_csv(EXT / 'plantwild_round2.csv'); w = pd.concat([w[~w.model.isin(w2.model.unique())], w2], ignore_index=True)
    for extra in ['plantwild_minimal.csv', 'plantwild_kd.csv', 'plantwild_plant.csv']:
        if (EXT / extra).exists():
            w3 = pd.read_csv(EXT / extra); w = pd.concat([w[~w.model.isin(w3.model.unique())], w3], ignore_index=True)
    NUM.append(f'PlantWild: {len(img)} images, kept {int(img.keep.sum())}, classes {img.label.nunique()}, exact dup {int(img.dup_md5.sum())}, '
               f'near dup {int(((img.min_dhash_dist <= 4) & ~img.dup_md5).sum())}')
    P = w.pivot_table(index=['split', 'seed'], columns='model', values='macro_f1')
    order = ['Swin-B-BGF-V3', 'DINOv2-B-BGF-V3', 'Swin-B', 'DINOv2-ViT-B14', 'DINOv2-B-LORA', 'BEiT-B', 'ViT-B16', 'CLIP-ViT-B16', 'DINOv2-B-PROBE', 'DeiT-S', 'TinyViT-11M',
             'DeiT-S-BGF-V3', 'TinyViT-11M-BGF-V3', 'LeafHybrid-11M-noLeaf', 'LeafHybrid-11M-noMS', 'LeafHybrid-11M', 'LeafHybrid-11M-B-LESION', 'LeafHybrid-11M-B-CROP', F, NOLEAF,
             'LeafHybrid-11M-MINIMAL', 'LeafHybrid-11M-KD-DINO', 'LeafHybrid-11M-PLANT']
    split_cols = ['split_lodo_plantvillage', 'split_lodo_plantcity', 'split_lodo_plantdoc']
    rows = []
    for m in order:
        if m not in P:
            continue
        g = w[w.model == m].groupby('split').macro_f1.mean()
        d = (P[F] - P[m]).dropna().groupby(level=0).mean()          # per held-out fold (3 checkpoints each)
        cmp_ = '-- & --' if m == F else f'{sgn(d.mean())} & {int((d > 0).sum())}/{len(d)}'
        # PlantWild rows: B-LESION and B-CROP also contain branch dropout and MixStyle, and B-CROP has no lesion pooling;
        # the plain '+ lesion pooling' / '+ crop head' labels read as cumulative steps from the first version, so name them fully
        PWN = {'LeafHybrid-11M-B-LESION': '\\quad + branch dropout, MixStyle, lesion pooling',
               'LeafHybrid-11M-B-CROP': '\\quad + branch dropout, MixStyle, crop head'}
        nm = PWN.get(m, NAME[m]) + (' + recipe' if m.endswith('BGF-V3') else '')
        nm = nm.replace(' (our backbone) + recipe', ' + recipe')
        rows.append(f'{nm} & {P[m].mean():.1f} & ' + ' & '.join(f'{g[s]:.1f}' for s in split_cols) + f' & {cmp_} \\\\')
        if m in ('DINOv2-B-PROBE', 'TinyViT-11M'):
            rows.append('\\midrule')
    write('plantwild.tex', rows)
    for a, b in [('TinyViT-11M-BGF-V3', 'TinyViT-11M'), ('LeafHybrid-11M-noMS', 'TinyViT-11M-BGF-V3'), ('LeafHybrid-11M-noLeaf', 'TinyViT-11M-BGF-V3'),
                 ('LeafHybrid-11M-B-LESION', 'LeafHybrid-11M'), (F, 'LeafHybrid-11M-B-LESION'), (F, 'TinyViT-11M-BGF-V3'), (F, 'DINOv2-ViT-B14'),
                 (F, 'DINOv2-B-LORA'), (F, 'DINOv2-B-PROBE'), ('DeiT-S-BGF-V3', 'DeiT-S')]:
        if a in P and b in P:
            d = (P[a] - P[b]).dropna(); f_ = d.groupby(level=0).mean()
            NUM.append(f'PlantWild {a} - {b}: {d.mean():+.2f} ckpts {int((d > 0).sum())}/{len(d)} folds {int((f_ > 0).sum())}/{len(f_)} per fold {f_.round(2).to_dict()}')
    # figure: PlantWild macro-F1 by model (mean and range over the 9 checkpoints)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False})
    o = [m for m in order if m in P][::-1]
    lab = {**{m: NAME[m] for m in o}, 'TinyViT-11M-BGF-V3': 'TinyViT-11M + recipe', F: 'LeafHybrid (final)', 'LeafHybrid-11M': 'LeafHybrid, first version',
           'LeafHybrid-11M-B-LESION': '  + br. dropout, MixStyle, lesion pool.', 'LeafHybrid-11M-B-CROP': '  + br. dropout, MixStyle, crop head', 'DINOv2-B-PROBE': 'DINOv2-B/14, linear probe',
           'DINOv2-B-LORA': 'DINOv2-B/14, LoRA', 'DINOv2-B-BGF-V3': 'DINOv2-B/14 + recipe', 'Swin-B-BGF-V3': 'Swin-B + recipe',
           NOLEAF: 'LeafHybrid without leaf head', 'LeafHybrid-11M-noMS': '  leaf-aware head only', 'LeafHybrid-11M-noLeaf': '  lesion blocks only',
           'LeafHybrid-11M-MINIMAL': 'LeafHybrid-Minimal', 'LeafHybrid-11M-KD-DINO': 'LeafHybrid, distilled from DINOv2-B',
           'LeafHybrid-11M-PLANT': 'LeafHybrid, whole-plant masks', 'DeiT-S-BGF-V3': 'DeiT-S + recipe'}
    col = lambda m: ('#d62728' if m in (F, NOLEAF, 'LeafHybrid-11M-MINIMAL') else '#ff9896') if m.startswith('LeafHybrid') else ('#1f77b4' if m.endswith('BGF-V3') else '#b0bec5')
    fig, ax = plt.subplots(figsize=(3.5, 4.1))
    y = np.arange(len(o)); mu = [P[m].mean() for m in o]
    ax.barh(y, mu, color=[col(m) for m in o], height=0.7)
    ax.errorbar(mu, y, xerr=[[P[m].mean() - P[m].min() for m in o], [P[m].max() - P[m].mean() for m in o]], fmt='none', ecolor='k', lw=0.6, capsize=1.5)
    ax.set_yticks(y); ax.set_yticklabels([lab[m].replace('$', '').replace('{=}', '=').replace('\\quad ', '  ') for m in o]); ax.set_xlabel('PlantWild macro-F1 (%)')
    ax.set_xlim(20, 65); fig.tight_layout(); fig.savefig(FIG / 'fig_plantwild.png', dpi=300); plt.close(fig)


# ------------------------------------------------------------------ trust: localization, reliability, robustness, efficiency
def trust_tables():
    L = pd.read_csv(EXT / 'lesion_localization.csv'); h = L[L['masks'] == 'hand']
    g = h.groupby('map').agg(on=('on_lesion', 'mean'), lift=('lift', 'median'), hit=('hit', 'mean'))
    rows = []
    for k, n in [('lesion_weights', 'Lesion-pooling weights (final)'), ('leaf_weights', 'Leaf weights (final)'),
                 ('gradcam_final', 'Grad-CAM (final)'), ('gradcam_backbone', 'Grad-CAM (TinyViT-11M + recipe)')]:
        rows.append(f'{n} & {g.loc[k, "on"]:.1f} & {g.loc[k, "lift"]:.2f} & {g.loc[k, "hit"] * 100:.0f} \\\\')
    # review round 7: pooling weights of the two alternative models (attention-MIL, class-activation pooling), same photographs
    alt = [(EXT / f'lesion_localization{sfx}.csv', n) for sfx, n in [('_abmil', 'Attention-MIL weights$^{*}$'), ('_campool', 'Class-activation pooling weights$^{*}$')]]
    if all(f.exists() for f, _ in alt):
        rows.append('\\midrule')
        for f, n in alt:
            a_ = pd.read_csv(f); a_ = a_[(a_['masks'] == 'hand') & (a_['map'] == 'lesion_weights')]
            rows.append(f'{n} & {a_.on_lesion.mean():.1f} & {a_.lift.median():.2f} & {a_.hit.mean() * 100:.0f} \\\\')
    write('lesion.tex', rows)
    pv = h.pivot_table(index='md5', columns='map', values='on_lesion'); d = pv.lesion_weights - pv.leaf_weights
    NUM.append(f'lesion images {h.md5.nunique()}, lesion share of leaf {h.lesion_share.mean():.3f}, lesion>leaf on {int((d > 0).sum())}/{len(d)} p={wilcoxon(d).pvalue:.1e}')
    r = pd.read_csv(EXT / 'final_reliability.csv')
    c = r[r.kind != 'indomain'].groupby('model')[['acc', 'mean_conf', 'ece', 'ece_cal', 'risk50']].mean()
    i_ = r[r.kind == 'indomain'].groupby('model')[['ece', 'ece_cal']].mean()
    C = pd.read_csv(EXT / 'corruption.csv'); C = C[C.kind == 'lodo']
    cl = C[C.corruption == 'clean'].set_index(['model', 'split', 'seed']).macro_f1
    cc = C[C.corruption != 'clean'].join(cl.rename('clean'), on=['model', 'split', 'seed'])
    a = cc.groupby('model').agg(clean=('clean', 'mean'), cor=('macro_f1', 'mean')); s3 = cc[cc.severity == 3].groupby('model').macro_f1.mean()
    rows = []
    for m, n in [('TinyViT-11M', 'TinyViT-11M, standard'), ('TinyViT-11M-BGF-V3', 'TinyViT-11M + recipe'), ('LeafHybrid-11M', '\\ours{}, first version'),
                 ('DINOv2-ViT-B14', 'DINOv2-B/14'), (F, '\\textbf{\\ours{} (final)}')]:
        x = c.loc[m]; e = EFF.loc[SAME_NET.get(m, m)]
        rows.append(f'{n} & {x.ece:.3f} & {i_.loc[m, "ece"]:.3f} / {i_.loc[m, "ece_cal"]:.3f} & {x.risk50 * 100:.0f} & {a.loc[m, "clean"]:.1f} & {a.loc[m, "cor"]:.1f} & '
                    f'{s3[m]:.1f} & {a.loc[m, "cor"] / a.loc[m, "clean"] * 100:.0f} & {e.GMACs:.2f} & {e.cpu_ms_bs1:.0f} & {e.gpu_img_per_s_bs128:.0f} \\\\')
    write('trust.tex', rows)
    q = pd.read_csv(EXT / 'quantization.csv')
    NUM.append('int8: ' + '; '.join(f'{s}: {x.f1_fp32:.1f}->{x.f1_int8:.1f} agree {x.agreement:.0f}' for s, x in q.set_index('split').iterrows())
               + f'; size {q.size_fp32_MB.mean():.1f}->{q.size_int8_MB.mean():.1f} MB; cpu {q.cpu_ms_fp32.mean():.0f}->{q.cpu_ms_int8.mean():.0f} ms')
    NUM.append('efficiency: ' + '; '.join(f'{m} {EFF.loc[m, "params_M"]:.2f}M {EFF.loc[m, "GMACs"]:.2f}G cpu {EFF.loc[m, "cpu_ms_bs1"]:.0f}ms gpu1 {EFF.loc[m, "gpu_ms_bs1"]:.1f}ms '
                                          f'tp {EFF.loc[m, "gpu_img_per_s_bs128"]:.0f}' for m in [F, 'TinyViT-11M-BGF-V3', 'DINOv2-ViT-B14', 'Swin-B']))


def repro_table():
    R = PR.repro_tables()
    rows = []
    O = PR.load(F)
    Rp = pd.read_csv(VC / 'results_repro' / F / f'results_{F}.csv'); Rp['kind'] = Rp.split_column.str.extract(r'split_(indomain|lodo|xfer)')[0]
    for k, n in [('indomain', 'In-domain'), ('lodo', 'LODO'), ('xfer', 'Transfer')]:
        o, r = O[O.kind == k].test_macro_f1 * 100, Rp[Rp.kind == k].test_macro_f1 * 100
        rows.append(f'{n} & {o.mean():.1f} ({len(o)}) & {r.mean():.1f} ({len(r)}) & {sgn(r.mean() - o.mean(), 1)} \\\\')
    rows.append(f'Cross-dataset & {R["cross_o"]:.1f} (27) & {R["cross_r"]:.1f} (27) & {sgn(R["cross_r"] - R["cross_o"], 1)} \\\\')
    write('repro.tex', rows)
    NUM.append(f'repro: mean abs split diff {R["mad"]:.2f}, p={R["p"]:.2f}')


# ------------------------------------------------------------------ errors of the final model
def error_tables():
    from sklearn.metrics import f1_score
    DROP = ['Tomato__yellow_leaf_curl_virus', 'Tomato__spider_mites', 'Corn__gray_leaf_spot']
    rows = []
    for sp, lab in [('split_lodo_plantvillage', '\\pv{}'), ('split_lodo_plantcity', '\\pc{}'), ('split_lodo_plantdoc', '\\pd{}')]:
        d = pd.concat([pd.read_csv(f) for f in glob.glob(str(VC / 'results' / F / 'preds' / f'{F}__{sp}__s*.csv'))])
        ok = d.label == d.pred; crop = d.label.str.split('__').str[0] == d.pred.str.split('__').str[0]
        hl = d.label.str.endswith('healthy') == d.pred.str.endswith('healthy')
        rec = [f'{(d[d.label == c].label == d[d.label == c].pred).mean() * 100:.0f}' if (d.label == c).any() else '--' for c in DROP]
        rows.append(f'{lab} & {len(d) // 3:,} & {ok.mean() * 100:.1f} & {crop.mean() * 100:.1f} & {hl.mean() * 100:.1f} & {((~ok) & crop).mean() * 100:.1f} & '
                    + ' & '.join(rec) + ' \\\\')
    write('errors.tex', rows)
    rows = []
    for m, n in [('DeiT-S', 'DeiT-S'), ('DINOv2-ViT-B14', 'DINOv2-B/14'), ('TinyViT-11M-BGF-V3', 'TinyViT-11M + recipe'), (F, '\\ours{} (final)')]:
        acc = {}
        for f in glob.glob(str(VC / 'results' / m / 'preds' / f'{m}__split_*__s*.csv')):
            sp = Path(f).stem.split('__')[1]; kind = 'lodo' if 'lodo' in sp else 'xfer' if 'xfer' in sp else None
            if kind is None:
                continue
            d = pd.read_csv(f); k = d[~d.label.isin(DROP)]
            s = lambda x: f1_score(x.label, x.pred, labels=sorted(x.label.unique()), average='macro', zero_division=0) * 100
            acc.setdefault(kind, []).append((s(d), s(k)))
        a = {k: np.mean(v, 0) for k, v in acc.items()}
        rows.append(f'{n} & {a["lodo"][0]:.1f} & {a["lodo"][1]:.1f} & {sgn(a["lodo"][1] - a["lodo"][0], 1)} & {a["xfer"][0]:.1f} & {a["xfer"][1]:.1f} & '
                    f'{sgn(a["xfer"][1] - a["xfer"][0], 1)} \\\\')
    write('mismatch.tex', rows)


# ------------------------------------------------------------------ nested (leave-one-domain-out) selection check
NEST = [('TinyViT-11M-BG', 'TinyViT-11M', 'Strong aug.\\ + lab.\\ swap', 'keep'), ('TinyViT-11M-BG-BNF', 'TinyViT-11M-BG', 'Frozen BatchNorm', 'keep'),
        ('TinyViT-11M-BG-BNF-DP0', 'TinyViT-11M-BG-BNF', 'No stochastic depth', 'keep'), ('TinyViT-11M-BGF-V3', 'TinyViT-11M-BG-BNF-DP0', 'Field-photo swap', 'keep'),
        ('DeiT-S-BGF-V3', 'DeiT-S', 'Whole recipe (DeiT-S)', 'keep'),
        ('TinyViT-11M-BGF-V3', 'TinyViT-11M-FIX-AUG', 'Background swap (on fixes + aug.)', 'keep'),
        ('LeafHybrid-11M', 'TinyViT-11M-BGF-V3', 'Lesion blocks + leaf head', 'keep'), ('LeafHybrid-11M-FD', 'LeafHybrid-11M', 'Branch dropout', 'keep'),
        ('LeafHybrid-11M-FD-MIXSTYLE', 'LeafHybrid-11M-FD', 'MixStyle', 'keep'), ('LeafHybrid-11M-B-LESION', 'LeafHybrid-11M-FD-MIXSTYLE', 'Lesion pooling', 'keep'),
        ('LeafHybrid-11M-B-CROP', 'LeafHybrid-11M-FD-MIXSTYLE', 'Crop head', 'keep'), (F, 'LeafHybrid-11M-B-LESION', 'Crop head on lesion pooling', 'keep'),
        (NOLEAF, F, 'Remove leaf head (final)', 'pre-registered'),
        ('TinyViT-11M-BGF-V3-P50', 'TinyViT-11M-BGF-V3', 'Token pruning', 'reject'), ('TinyViT-11M-BGF-V3-ZS', 'TinyViT-11M-BGF-V3', 'Zoom-out + species head', 'reject'),
        ('DeiT-S-BG-SDPM', 'DeiT-S-BG', 'SDPM losses', 'reject'), ('DeiT-S-KD', 'DeiT-S', 'Logit distillation', 'reject')]
DSN = ['plantvillage', 'plantcity', 'plantdoc']


def nested_table():
    rows = []
    for a, b, n, act in NEST:
        if not (done(a, 27) and done(b, 27)):
            continue
        cells, dec = [], []
        for T in DSN:
            o = [d for d in DSN if d != T]
            sp = [f'split_xfer_{o[0]}_to_{o[1]}', f'split_xfer_{o[1]}_to_{o[0]}']
            A, B = PR.load(a), PR.load(b); k = ['split_column', 'seed']
            m = A[A.split_column.isin(sp)][k + ['test_macro_f1']].merge(B[k + ['test_macro_f1']], on=k)
            d = ((m.test_macro_f1_x - m.test_macro_f1_y) * 100).mean()
            cells.append(sgn(d)); dec.append(d > 0)
        nd = 'keep' if sum(dec) == 3 else ('reject' if sum(dec) == 0 else f'keep in {sum(dec)}/3')
        rows.append(f'{n} & {act} & ' + ' & '.join(cells) + f' & {nd} \\\\')
    write('nested.tex', rows)


def forest_figure():
    """Effect of removing each part (split-level mean and 95% t-interval over the nine cross-dataset splits)."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    REM = [('TinyViT-11M-BGF-V3', 'TinyViT-11M', 'whole recipe (from the backbone)'), ('TinyViT-11M-BG', 'TinyViT-11M', 'aug. + lab. swap (from the backbone)'),
           ('TinyViT-11M-BG-BNF', 'TinyViT-11M-BG', 'frozen BatchNorm'), ('TinyViT-11M-BGF-V3', 'TinyViT-11M-BG-BNF-DP0', 'field-photo swap'),
           ('LeafHybrid-11M', 'LeafHybrid-11M-noMS', 'lesion blocks (first version)'), ('LeafHybrid-11M', 'LeafHybrid-11M-noLeaf', 'leaf-aware head (first version)'),
           ('LeafHybrid-11M-FD', 'LeafHybrid-11M', 'branch dropout'), ('LeafHybrid-11M-B-LESION', 'LeafHybrid-11M-FD-LESION', 'MixStyle (lesion model)'),
           (F, 'LeafHybrid-11M-B-CROP', 'lesion pooling (final)'), (F, 'LeafHybrid-11M-B-LESION', 'crop head (final)'),
           (F, 'LeafHybrid-11M-FD-MIXSTYLE', 'both heads (final)'), (F, 'TinyViT-11M-BGF-V3', 'all proposed layers (final)')]
    rows = [(n, SP(b, a)) for a, b, n in REM]           # without - with
    plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(3.6, 3.3)); y = np.arange(len(rows))[::-1]
    for yi, (n, r) in zip(y, rows):
        c = '#c62828' if r['p'] < ALPHA else ('#ef9a9a' if r['p'] < 0.05 else '#90a4ae')
        ax.plot([r['lo'], r['hi']], [yi, yi], color=c, lw=2); ax.plot(r['mean'], yi, 'o', color=c, ms=3.5)
    ax.axvline(0, color='k', lw=0.7); ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows])
    ax.set_xlabel('$\\Delta$ macro-F1 when removed')
    fig.legend([Line2D([], [], color=c, lw=2) for c in ('#c62828', '#ef9a9a', '#90a4ae')], ['established', '$p<0.05$', 'not significant'],
               frameon=False, loc='lower center', ncol=3, fontsize=6)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(FIG / 'fig_forest.png', dpi=300); plt.close(fig)


def copy_static():
    q1 = Path.home() / 'Plant' / 'paper_q1' / 'tables'
    for t in ['datasets.tex', 'classes.tex']:
        shutil.copy(q1 / t, TAB / t)
    pf = VC / 'panel_report' / 'figs'
    # fig_method / fig_architecture are drawn by make_diagrams.py (PDF + PNG) and must not be overwritten here
    for src, dst in [('i_bgswap.png', 'fig_bgswap.png'),
                     ('i_datasets.png', 'fig_datasets.png'), ('b_params.png', 'fig_params.png'), ('a_forest.png', 'fig_forest.png'),
                     ('a_directions.png', 'fig_directions.png'), ('i_leafmap.png', 'fig_leafmap.png'), ('i_classes.png', 'fig_classes.png'),
                     ('c_lodo.png', 'fig_curves.png'), ('d_leafmask.png', 'fig_leafmask.png')]:
        shutil.copy(pf / src, FIG / dst)


if __name__ == '__main__':
    # copy_static() gathered the two hand-written tables (datasets, classes, already in tables/) and the photo figures
    # from the authors' working folders; it is not needed to regenerate the result tables.
    main_table(); ablation_tables(); rejected_table(); persplit_table(); external_tables(); trust_tables(); repro_table(); error_tables(); nested_table(); forest_figure()
    for m in [F, 'TinyViT-11M-BGF-V3', 'DINOv2-ViT-B14', 'DINOv2-B-LORA', 'DINOv2-B-PROBE', 'TinyViT-11M', 'DeiT-S', 'DeiT-S-BGF-V3']:
        s = PR.stats(m); NUM.append(f'stats {m}: params {s["params"]:.2f} ind {s["ind"]:.1f} lodo {s["lodo"]:.1f} xfer {s["xfer"]:.1f} cross {s["cross"]:.1f}')
    (TAB / 'numbers.txt').write_text('\n'.join(NUM) + '\n')
    print('\n'.join(NUM))
