"""Helpers shared by the paper scripts: load the per-run result files and summarize them.
Extracted from the authors' internal report script so that paper/make_ieee_assets.py and external/review7_stats.py run alone."""
import glob
from pathlib import Path
import numpy as np, pandas as pd

VC = Path(__file__).resolve().parent.parent   # repository root


def load(m):
    f = VC / 'results' / m / f'results_{m}.csv'
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d['kind'] = d.split_column.str.extract(r'split_(indomain|lodo|xfer)')[0]
    return d


def stats(m):
    d = load(m)
    g = d.groupby('kind').test_macro_f1.mean() * 100
    x = d[d.kind != 'indomain']
    return dict(n=len(d), params=d.params_M.iloc[0], ind=g.get('indomain', np.nan), lodo=g.get('lodo', np.nan),
                xfer=g.get('xfer', np.nan), cross=x.test_macro_f1.mean() * 100, ncross=len(x))


def paired(a, b, kinds=('lodo', 'xfer'), boot=4000):
    from scipy.stats import wilcoxon
    A, B = load(a), load(b)
    k = ['split_column', 'seed']
    m = A[A.kind.isin(kinds)][k + ['test_macro_f1']].merge(B[k + ['test_macro_f1']], on=k)
    d = ((m.test_macro_f1_x - m.test_macro_f1_y) * 100).values
    p = wilcoxon(d).pvalue if len(d) > 5 and np.abs(d).sum() > 0 else np.nan
    rng = np.random.default_rng(0)
    bs = rng.choice(d, (boot, len(d))).mean(1)
    return dict(mean=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), wins=int((d > 0).sum()), n=len(d), p=p)


def fp(p):
    return '–' if np.isnan(p) else ('<\u00a00.001' if p < 0.001 else f'{p:.3f}')


NAME = {'PlantXViT': 'PlantXViT', 'MobileViT-S': 'MobileViT-S', 'DeiT-Ti': 'DeiT-Ti', 'DeiT-S': 'DeiT-S', 'Swin-T': 'Swin-T',
        'MaxViT-T': 'MaxViT-T', 'CLIP-ViT-B16': 'CLIP ViT-B/16', 'ViT-B16': 'ViT-B/16', 'Swin-B': 'Swin-B', 'BEiT-B': 'BEiT-B/16',
        'DINOv2-ViT-B14': 'DINOv2-B/14', 'DeiT-S-BGF-V3': 'DeiT-S + recipe', 'TinyViT-11M': 'TinyViT-11M (plain)',
        'TinyViT-11M-BGF-V3': 'TinyViT-11M + recipe', 'TinyViT-5M': 'TinyViT-5M (plain)', 'TinyViT-5M-BGF-V3': 'TinyViT-5M + recipe',
        'LeafHybrid-11M': 'LeafHybrid-11M', 'LeafHybrid-5M': 'LeafHybrid-5M', 'LeafHybrid-11M-FD-MIXSTYLE': 'LeafHybrid + head fix + MixStyle',
        'LeafHybrid-11M-B-LESION': 'LeafHybrid + lesion pooling', 'LeafHybrid-11M-B-CROP': 'LeafHybrid + crop → disease head',
        'LeafHybrid-11M-B-LESCROP': 'LeafHybrid + lesion pooling + crop head (final model)',
        'ResNet18-BGF-V3': 'ResNet-18 + our recipe', 'EfficientNet-B0-BGF-V3': 'EfficientNet-B0 + our recipe',
        'EffFormerV2-S2-BGF-V3': 'EfficientFormerV2-S2 + our recipe'}
BEST = 'LeafHybrid-11M-B-LESCROP'      # final model (2026-11-16, 30 runs)
LES = 'LeafHybrid-11M-B-LESION'
# Field-PV: Gui et al. 2021, Table 3 (n, accuracy of their improved 38-class model) for the 18 classes they list per class
GUI18 = {'Apple___Apple_scab': (32, .6563), 'Apple___Black_rot': (19, .7368), 'Apple___Cedar_apple_rust': (12, .5833), 'Apple___healthy': (9, .8888),
         'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': (22, .9545), 'Corn_(maize)___Common_rust_': (15, .6667), 'Corn_(maize)___healthy': (28, 1.0),
         'Corn_(maize)___Northern_Leaf_Blight': (17, .5882), 'Tomato___Bacterial_spot': (10, .6), 'Tomato___Early_blight': (19, .8421),
         'Tomato___healthy': (11, .2727), 'Tomato___Late_blight': (28, .8929), 'Tomato___Leaf_Mold': (17, .8235), 'Tomato___Septoria_leaf_spot': (17, 1.0),
         'Tomato___Spider_mites Two-spotted_spider_mite': (11, .0909), 'Tomato___Target_Spot': (11, 0.0), 'Tomato___Tomato_mosaic_virus': (8, .125),
         'Tomato___Tomato_Yellow_Leaf_Curl_Virus': (37, .9469)}


def fpv(m):
    """Field-PV accuracy of model m: all 38 classes (mean, sd, per seed) and on Gui's 18 per-class classes (mean over seeds)."""
    f = VC / 'results_fieldpv' / m / f'results_{m}.csv'
    if not f.exists():
        return None
    d = pd.read_csv(f)
    a18 = []
    for pf in sorted(glob.glob(str(VC / 'results_fieldpv' / m / 'preds' / '*.csv'))):
        q = pd.read_csv(pf); q = q[q.label.isin(GUI18)]
        a18.append((q.label == q.pred).mean() * 100)
    g18 = sum(n * a for n, a in GUI18.values()) / sum(n for n, _ in GUI18.values()) * 100
    return dict(mean=d.test_acc.mean() * 100, sd=d.test_acc.std() * 100, runs=sorted(d.test_acc * 100), f1=d.test_macro_f1.mean() * 100,
                a18=np.mean(a18) if a18 else np.nan, gui18=g18, n=len(d))


# ------------------------------------------------------------------------------------------------ figures


def repro_tables():
    """Final model retrained with new seeds 45-47 on every split (separate output) against the original runs (seeds 42-44)."""
    from scipy.stats import wilcoxon
    f = VC / 'results_repro' / BEST / f'results_{BEST}.csv'
    if not f.exists():
        return None
    Rp = pd.read_csv(f); Rp['kind'] = Rp.split_column.str.extract(r'split_(indomain|lodo|xfer)')[0]
    O = load(BEST)
    n = len(Rp)
    kinds = [('indomain', 'in-domain'), ('lodo', 'leave-one-dataset-out'), ('xfer', 'transfer')]
    t1 = ['| protocol (macro-F1, mean over runs) | original runs (seeds 42–44) | reproduction (seeds 45–47) | difference |', '|---|---:|---:|---:|']
    for k, lab in kinds:
        o, r = O[O.kind == k].test_macro_f1 * 100, Rp[Rp.kind == k].test_macro_f1 * 100
        if not len(r):
            continue
        t1.append(f'| {lab} | {o.mean():.1f} ({len(o)} runs) | {r.mean():.1f} ({len(r)} runs) | {r.mean() - o.mean():+.1f} |')
    oc, rc = O[O.kind != 'indomain'].test_macro_f1 * 100, Rp[Rp.kind != 'indomain'].test_macro_f1 * 100
    t1.append(f'| **cross-dataset mean** | **{oc.mean():.1f}** ({len(oc)} runs) | **{rc.mean():.1f}** ({len(rc)} runs) | **{rc.mean() - oc.mean():+.1f}** |')
    lab_ = {s_: l for s_, l, _ in SPL}
    go = O.groupby('split_column').test_macro_f1.agg(['mean', 'std']) * 100
    gr = Rp.groupby('split_column').test_macro_f1.agg(['mean', 'std', 'count'])
    gr[['mean', 'std']] *= 100
    t2 = ['| split | original | reproduction | difference |', '|---|---:|---:|---:|']
    diffs = []
    for s_, _, _ in SPL:
        if s_ not in gr.index:
            continue
        d = gr.loc[s_, 'mean'] - go.loc[s_, 'mean']; diffs.append(d)
        sd_o = '' if go.loc[s_, 'std'] != go.loc[s_, 'std'] else f' ± {go.loc[s_, "std"]:.1f}'
        sd_r = '' if gr.loc[s_, 'std'] != gr.loc[s_, 'std'] else f' ± {gr.loc[s_, "std"]:.1f}'
        t2.append(f'| {lab_[s_]} | {go.loc[s_, "mean"]:.1f}{sd_o} | {gr.loc[s_, "mean"]:.1f}{sd_r} | {d:+.1f} |')
    p = wilcoxon(diffs).pvalue if len(diffs) > 5 else float('nan')
    refs = {m: stats(m)['cross'] for m in ['DINOv2-ViT-B14', 'TinyViT-11M-BGF-V3', 'LeafHybrid-11M-B-LESION', 'LeafHybrid-11M-B-CROP']}
    return dict(n=n, t1='\n'.join(t1), t2='\n'.join(t2), p=p, mad=float(np.mean(np.abs(diffs))), cross_o=oc.mean(), cross_r=rc.mean(), refs=refs,
                done=n >= 36)




SPL = [('split_indomain', 'PV → PV', 'in-domain'), ('split_indomain_plantcity', 'PC → PC', 'in-domain'), ('split_indomain_plantdoc', 'PD → PD', 'in-domain'),
       ('split_lodo_plantvillage', 'PC + PD → PV', 'LODO'), ('split_lodo_plantcity', 'PV + PD → PC', 'LODO'), ('split_lodo_plantdoc', 'PV + PC → PD', 'LODO'),
       ('split_xfer_plantvillage_to_plantcity', 'PV → PC', 'transfer'), ('split_xfer_plantvillage_to_plantdoc', 'PV → PD', 'transfer'),
       ('split_xfer_plantcity_to_plantvillage', 'PC → PV', 'transfer'), ('split_xfer_plantcity_to_plantdoc', 'PC → PD', 'transfer'),
       ('split_xfer_plantdoc_to_plantvillage', 'PD → PV', 'transfer'), ('split_xfer_plantdoc_to_plantcity', 'PD → PC', 'transfer')]
DET = [('DINOv2-ViT-B14', 'DINOv2-B/14 (86M)'), ('TinyViT-11M-BGF-V3', 'backbone + recipe'), ('LeafHybrid-11M', 'LeafHybrid-11M'),
       ('LeafHybrid-11M-B-LESION', '+ lesion pooling'), ('LeafHybrid-11M-B-CROP', '+ crop head'), ('LeafHybrid-11M-B-LESCROP', 'final: lesion + crop')]


