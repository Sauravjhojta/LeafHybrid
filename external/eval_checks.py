"""Evaluation-only checks on saved checkpoints, all 27 cross-dataset runs (no training):
  1. weight interpolation (WiSE-FT, Wortsman et al., CVPR 2022): backbone = alpha * fine-tuned + (1 - alpha) * pretrained,
     fine-tuned head and our own layers kept (no Phase-1 weights are saved, so the pretrained backbone is the anchor)
  2. prediction ensembles: mean of the test probabilities of two models (diagnostic: not a lightweight model)
  3. crop gating: prediction restricted to the classes of the predicted crop, and of the true crop (ceiling of a
     hierarchical crop -> disease head)
  4. reliability (after Xiang et al. 2026, Front. Plant Sci. 17:1826962), for the plain backbone, the recipe and LeafHybrid,
     cross-dataset AND in-domain runs: mean confidence, expected calibration error (15 bins) and Brier score before and
     after temperature scaling (T fitted on the SOURCE validation rows: no target data), selective risk at 80 % and 50 %
     coverage; Grad-CAM on the final 7x7 map for 200 test images per run: share of the map in the image border
     (outer 10 % on each side = 36 % of the area) and share on the leaf (leaf masks of the test images);
     for LeafHybrid the same two shares of its leaf-score map.   -> results/external/reliability.csv
Choose alpha on the development run only (split_lodo_plantcity, seed 42); every other number is then a report.
Usage (GPU job): python external/eval_checks.py [--limit N] [--device cpu] [--splits a,b] [--seeds 42]
Output: results/external/eval_checks.csv"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import vit_baselines as vb
from PIL import Image

MAIN = ['TinyViT-11M-BGF-V3', 'LeafHybrid-11M']          # 22a, 24a: interpolation + gating
PARTNER = 'DeiT-S-BGF-V3'                                 # 17c: ensemble partner
ALPHAS = [0.5, 0.7, 0.8, 0.9]
DEV = ('split_lodo_plantcity', 42)
REL = ['TinyViT-11M', 'TinyViT-11M-BGF-V3', 'LeafHybrid-11M']     # plain backbone, + recipe, + our layers
N_CAM = 200


def nll_T(logp, y, T):
    z = logp / T
    z = z - z.max(1, keepdims=True)
    return -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean()


def fit_temperature(P, y):
    """One scalar T that minimizes the negative log-likelihood of softmax(log p / T) (temperature scaling)."""
    logp = np.log(np.clip(P, 1e-12, 1))
    grid = np.exp(np.linspace(np.log(0.05), np.log(10), 320))
    return float(grid[int(np.argmin([nll_T(logp, y, T) for T in grid]))])


def scale(P, T):
    z = np.log(np.clip(P, 1e-12, 1)) / T
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def reliability(P, y, bins=15):
    conf, pred = P.max(1), P.argmax(1); ok = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(ok[m].mean() - conf[m].mean())
    onehot = np.zeros_like(P); onehot[np.arange(len(y)), y] = 1
    order = np.argsort(-conf)
    risk = lambda cov: 1 - ok[order[:max(1, int(round(cov * len(y))))]].mean()
    return dict(acc=ok.mean() * 100, mean_conf=conf.mean() * 100, ece=ece, brier=((P - onehot) ** 2).sum(1).mean(),
                risk80=risk(0.8), risk50=risk(0.5))


def last_stage(model):
    return (model.backbone if hasattr(model, 'backbone') else model).stages[-1]


def cam_shares(model, paths, mask_paths, mean, std, device, bs=50):
    """Grad-CAM of the predicted class on the final feature map, upsampled to the image: share of its mass in the
    border (outer 10 % on each side) and on the leaf (where a leaf mask exists). Same for LeafHybrid's leaf-score map."""
    import torchvision.transforms as T
    import torch.nn.functional as F
    tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(mean, std)])
    tm = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.NEAREST), T.CenterCrop(224), T.ToTensor()])
    border = torch.ones(224, 224, device=device); border[22:202, 22:202] = 0
    out = dict(cam_border=[], cam_leaf=[], map_border=[], map_leaf=[])
    model.eval(); keep = {}
    def grab(m, i, o):                 # must return None: a returned value would replace the layer's output
        if o.requires_grad:            # not in the no-grad pass of leaf_map
            o.retain_grad(); keep['f'] = o
    h = last_stage(model).register_forward_hook(grab)
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(p).convert('RGB')) for p in paths[i:i + bs]]).to(device)
        mk = [tm(Image.open(m).convert('L'))[0].to(device) if m else None for m in mask_paths[i:i + bs]]
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            model(x).float().max(1).values.sum().backward()
        f = keep['f']; cam = F.relu((f.grad.mean((2, 3), keepdim=True) * f).sum(1, keepdim=True)).detach().float()
        maps = {'cam': F.interpolate(cam, size=224, mode='bilinear', align_corners=False)[:, 0]}
        if hasattr(model, 'leaf_map') and getattr(model, 'mode', 'none') != 'none':
            maps['map'] = model.leaf_map(x, size=(224, 224))[:, 0].float()
        for name, mp in maps.items():
            tot = mp.sum((1, 2)).clamp_min(1e-8)
            out[name + '_border'] += ((mp * border).sum((1, 2)) / tot).tolist()
            out[name + '_leaf'] += [float((mp[j] * (mk[j] > 0.5)).sum() / tot[j]) for j in range(len(mk)) if mk[j] is not None]
    h.remove(); model.zero_grad(set_to_none=True)
    return {k: float(np.mean(v)) * 100 if v else float('nan') for k, v in out.items()}


def mask_index(data):
    out = {}
    for d in ['masks', 'masks_v3']:
        f = data / d / 'index.csv'
        if f.exists():
            ix = pd.read_csv(f, dtype={'md5': str}); ix = ix[ix.ok.astype(bool)]
            out.update({h: str(data / d / f'{h}.png') for h in ix.md5})
    return out


class DS(torch.utils.data.Dataset):
    def __init__(self, paths, tf): self.p, self.tf = paths, tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(self.p[i]).convert('RGB'))


@torch.no_grad()
def probs(model, paths, mean, std, device, bs=256, workers=4):
    import torchvision.transforms as T
    tf = T.Compose([T.Resize(int(round(224 / 0.875))), T.CenterCrop(224), T.ToTensor(), T.Normalize(mean, std)])
    dl = torch.utils.data.DataLoader(DS(paths, tf), batch_size=bs, num_workers=workers, pin_memory=device != 'cpu')
    model.eval(); out = []
    for x in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.float16, enabled=device != 'cpu'):
            p = (model(x).float().softmax(1) + model(torch.flip(x, dims=[3])).float().softmax(1)) / 2
        out.append(p.cpu())
    return torch.cat(out).numpy()


def interpolate(ft_state, pre_state, alpha):
    """Backbone weights alpha * fine-tuned + (1 - alpha) * pretrained; head, our layers and buffers stay fine-tuned."""
    out, n = {}, 0
    for k, v in ft_state.items():
        kk = k[len('backbone.'):] if k.startswith('backbone.') else (k if not k.split('.')[0] in OURS else None)
        p = pre_state.get(kk) if kk is not None else None
        is_head = kk is not None and kk.startswith(('head.', 'fc.', 'head_dist.'))
        if p is not None and not is_head and v.is_floating_point() and p.shape == v.shape and 'running_' not in k:
            out[k] = alpha * v + (1 - alpha) * p.to(v.dtype); n += 1
        else:
            out[k] = v
    return out, n


OURS = {'scorer', 'scorer3', 'norm3', 'proj3', 'ms_blocks', 'sp_head', 'scorer_p', 'dom_tok', 'dom_img'}


def gate(P, classes, y):
    crop = np.array([c.split('__')[0] for c in classes]); crops = sorted(set(crop))
    M = np.stack([crop == c for c in crops])                       # crops x classes
    pc = P @ M.T                                                    # probability of each crop
    pred_crop = pc.argmax(1)
    Pg = np.where(M[pred_crop], P, -1.0)                            # only classes of the predicted crop
    Po = np.where(M[[crops.index(crop[t]) for t in y]], P, -1.0)    # only classes of the true crop (ceiling)
    return Pg, Po, float((np.array(crops)[pred_crop] == crop[y]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--device', default='cuda')
    ap.add_argument('--splits', default=''); ap.add_argument('--seeds', default='42,43,44')
    a = ap.parse_args()
    import timm
    vb.import_torch()
    data = HERE / 'data'
    man = vb.read_manifest(data); folds = vb.read_folds(data, man)
    splits = a.splits.split(',') if a.splits else [c for st in (2, 3, 1) for c, _ in vb.STAGES[st]]
    masks = mask_index(data); rel = []
    relf = HERE / 'results' / 'external' / 'reliability.csv'
    seeds = [int(s) for s in a.seeds.split(',')]
    outf = HERE / 'results' / 'external' / 'eval_checks.csv'
    rows = []
    for col in splits:
        te = vb.test_rows(man, folds, col)
        if a.limit:
            te = te.sample(min(a.limit, len(te)), random_state=0).reset_index(drop=True)
        classes = folds[col]['classes']; y = te.label.map({c: i for i, c in enumerate(classes)}).values
        paths = [str(data / p) for p in te.img_path]
        key = vb.train_key(man, col)
        indomain = 'indomain' in col
        va = man[(man[col] == 'val') & man.label.isin(set(classes))]
        if a.limit:
            va = va.sample(min(a.limit, len(va)), random_state=0)
        yv = va.label.map({c: i for i, c in enumerate(classes)}).values
        vpaths = [str(data / p) for p in va.img_path]
        cam = te.sample(min(N_CAM, len(te)), random_state=0)
        cpaths, cmasks = [str(data / p) for p in cam.img_path], [masks.get(h, '') for h in cam.md5]
        for seed in ([42] if indomain else seeds):
            P = {}
            for tag in ([] if indomain else MAIN + [PARTNER]) + [t for t in REL if indomain or t not in MAIN]:
                vb.set_model(tag)
                meta, pt = vb.find_trained(key, seed, HERE / 'results' / tag / 'checkpoints')
                if pt is None:
                    print(f'no checkpoint: {tag} {col} s{seed}'); continue
                c = torch.load(pt, map_location='cpu', weights_only=False)
                assert c['classes'] == classes, (tag, col)
                ft = {k: v.float() if v.is_floating_point() else v for k, v in c['state_dict'].items()}
                model = vb.build_model(len(classes), pretrained=False)[0]
                model.load_state_dict(ft); model.to(a.device)
                P[tag] = probs(model, paths, c['mean'], c['std'], a.device)
                rec = lambda method, Pm, **kw: rows.append(dict(model=tag, split=col, seed=seed, method=method, n=len(y),
                                                                acc=vb.scores(y, Pm)[0]['acc'] * 100, macro_f1=vb.scores(y, Pm)[0]['macro_f1'] * 100, **kw))
                if tag in REL:      # reliability: confidence vs correctness, and where the model looks
                    T = fit_temperature(probs(model, vpaths, c['mean'], c['std'], a.device), yv) if len(yv) else 1.0
                    r0, r1 = reliability(P[tag], y), reliability(scale(P[tag], T), y)
                    rel.append(dict(model=tag, split=col, seed=seed, kind='indomain' if indomain else ('lodo' if 'lodo' in col else 'xfer'),
                                    n=len(y), temperature=T, **r0, ece_cal=r1['ece'], brier_cal=r1['brier'], mean_conf_cal=r1['mean_conf'],
                                    risk80_cal=r1['risk80'], risk50_cal=r1['risk50'],
                                    **cam_shares(model, cpaths, cmasks, c['mean'], c['std'], a.device)))
                    pd.DataFrame(rel).to_csv(relf if not a.limit else str(relf).replace('.csv', '_dryrun.csv'), index=False)
                if indomain:
                    del model; continue
                rec('base', P[tag])
                if tag in MAIN:
                    Pg, Po, crop_acc = gate(P[tag], classes, y)
                    rec('gate_predicted_crop', Pg, crop_acc=crop_acc * 100); rec('gate_true_crop', Po, crop_acc=crop_acc * 100)
                    pre = timm.create_model(vb.TIMM_NAME, pretrained=True, num_classes=len(classes), **vb.MODEL_KW).state_dict()
                    for al in ALPHAS:
                        st, n = interpolate(ft, pre, al)
                        model.load_state_dict(st)
                        rec(f'wise_{al}', probs(model, paths, c['mean'], c['std'], a.device), n_interp=n)
                del model
            if indomain:
                print(f'{col} s{seed}: reliability only', flush=True); continue
            tag = 'ensemble'
            for name, pair in [('LeafHybrid-11M+DeiT-S-BGF-V3', ('LeafHybrid-11M', PARTNER)), ('LeafHybrid-11M+TinyViT-11M-BGF-V3', tuple(MAIN))]:
                if all(t in P for t in pair):
                    Pm = (P[pair[0]] + P[pair[1]]) / 2; sc = vb.scores(y, Pm)[0]
                    rows.append(dict(model=name, split=col, seed=seed, method='ensemble', n=len(y), acc=sc['acc'] * 100, macro_f1=sc['macro_f1'] * 100))
            r = pd.DataFrame(rows); r.to_csv(outf if not a.limit else str(outf).replace('.csv', '_dryrun.csv'), index=False)
            last = r[(r.split == col) & (r.seed == seed)]
            print(f'{col} s{seed}: ' + '  '.join(f'{m[:9]}/{k} {v:.1f}' for (m, k), v in last.set_index(['model', 'method']).macro_f1.items()), flush=True)
    summarize(pd.DataFrame(rows))
    r = pd.DataFrame(rel)
    if len(r):
        print('\n===== reliability (mean over runs) =====')
        cols = ['acc', 'mean_conf', 'ece', 'ece_cal', 'brier', 'brier_cal', 'risk80', 'risk50', 'temperature', 'cam_border', 'cam_leaf', 'map_border', 'map_leaf']
        print(r.groupby(['kind', 'model'])[cols].mean().round(3).to_string())


def summarize(r):
    from scipy.stats import wilcoxon
    print('\n===== paired against each model\'s own base (macro-F1, all runs) =====')
    for tag in MAIN:
        b = r[(r.model == tag) & (r.method == 'base')].set_index(['split', 'seed']).macro_f1
        for m in [x for x in r[r.model == tag].method.unique() if x != 'base']:
            d = (r[(r.model == tag) & (r.method == m)].set_index(['split', 'seed']).macro_f1 - b).dropna()
            dev = d.get(DEV, float('nan')); rest = d.drop(DEV, errors='ignore')
            p = wilcoxon(rest).pvalue if len(rest) > 5 and rest.abs().sum() > 0 else float('nan')
            print(f'{tag:22s} {m:22s} base {b.mean():.2f} -> {b.mean() + d.mean():.2f}  diff {d.mean():+.2f}  wins {(d > 0).sum()}/{len(d)}  '
                  f'| dev run {dev:+.2f} | other runs {rest.mean():+.2f} p={p:.3g}')
    for name in r[r.method == 'ensemble'].model.unique():
        e = r[r.model == name].set_index(['split', 'seed']).macro_f1
        for tag in name.split('+'):
            b = r[(r.model == tag) & (r.method == 'base')].set_index(['split', 'seed']).macro_f1
            d = (e - b).dropna(); p = wilcoxon(d).pvalue if len(d) > 5 else float('nan')
            print(f'ensemble {name}: {e.mean():.2f} vs {tag} {b.mean():.2f}  diff {d.mean():+.2f} wins {(d > 0).sum()}/{len(d)} p={p:.3g}')


if __name__ == '__main__':
    main()
