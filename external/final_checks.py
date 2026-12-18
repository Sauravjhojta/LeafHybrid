"""Reliability and attention checks of the FINAL model against its references (no training), all saved checkpoints.

Issues 2 and 4 of the 16 November list:
  2. Grad-CAM vs the built-in leaf map: share of the map on the leaf (leaf masks of the test images) and in the image border
     (outer 10 % on each side = 36 % of the area); for the final model also the share of its LESION pooling weights.
  4. Calibration: accuracy, mean confidence, expected calibration error (15 bins), Brier score, before and after temperature
     scaling (T fitted on the SOURCE validation rows, no target data), selective risk at 80 % / 50 % coverage.
Models: plain TinyViT-11M, + recipe, LeafHybrid-11M, final model (LeafHybrid-11M-B-LESCROP), DINOv2-B (calibration only:
plain ViT, no stage map for Grad-CAM). All 30 runs of each (in-domain seed 42 only).
Usage (GPU job): python external/final_checks.py [--limit N] [--splits a,b] [--seeds 42,43,44]
Output: results/external/final_reliability.csv"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'external'))
import vit_baselines as vb
from eval_checks import fit_temperature, scale, reliability, probs, mask_index, last_stage, N_CAM
from PIL import Image

MODELS = ['TinyViT-11M', 'TinyViT-11M-BGF-V3', 'LeafHybrid-11M', 'LeafHybrid-11M-B-LESCROP', 'DINOv2-ViT-B14']


def lesion_weights(model, x):
    """Final model: the 14x14 pooling weights. Returns (leaf weight w, lesion weight a), each B x 14 x 14, sum-normalized."""
    import torch.nn.functional as F
    f3, _ = model._features(x)
    if getattr(model, 'scorer3', None) is not None:
        w = torch.sigmoid(model.scorer3(f3).float())
    else:                       # no leaf head (e.g. LeafHybrid-Minimal): every token counts as leaf
        w = torch.ones_like(f3[:, :1], dtype=torch.float32)
    ff = f3.float()
    mean = (ff * w).sum((2, 3), keepdim=True) / w.sum((2, 3), keepdim=True).clamp_min(1e-6)
    lp = getattr(model, 'lespool', 'dev')
    if lp == 'abmil':           # attention-MIL pooling variant (reviewer round 7: explanation metrics of the alternatives)
        e = model.att_les(ff).float().flatten(1)
    elif lp == 'cam':           # class-activation pooling variant: max class logit of each token, as in leafhead._pool14
        head = model.backbone.head
        t = model.proj3(model.norm3(ff.permute(0, 2, 3, 1)))
        e = head.fc(head.pre_logits(t)).float().amax(-1).flatten(1)
    else:
        dev = 1 - F.cosine_similarity(ff, mean, dim=1).unsqueeze(1)
        e = (model.lesion14 * dev + model.scorer_les(f3).float()).flatten(1)
    a = (w.flatten(1) * torch.softmax(e, 1)).view_as(w)
    nrm = lambda t: (t / t.sum((2, 3), keepdim=True).clamp_min(1e-8))[:, 0]
    return nrm(w), nrm(a)


def shares(model, tag, paths, mask_paths, mean, std, device, bs=50):
    """Grad-CAM (all hybrid models), leaf map (LeafHybrid models), lesion weights (final model): share on leaf / border."""
    import torchvision.transforms as T
    import torch.nn.functional as F
    tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(mean, std)])
    tm = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.NEAREST), T.CenterCrop(224), T.ToTensor()])
    border = torch.ones(224, 224, device=device); border[22:202, 22:202] = 0
    out = {}
    has_stages = hasattr(model.backbone if hasattr(model, 'backbone') else model, 'stages')
    keep = {}
    def grab(m, i, o):
        if o.requires_grad:
            o.retain_grad(); keep['f'] = o
    h = last_stage(model).register_forward_hook(grab) if has_stages else None
    model.eval()
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(p).convert('RGB')) for p in paths[i:i + bs]]).to(device)
        mk = [tm(Image.open(m).convert('L'))[0].to(device) if m else None for m in mask_paths[i:i + bs]]
        maps = {}
        if has_stages:
            with torch.enable_grad():
                model.zero_grad(set_to_none=True)
                model(x).float().max(1).values.sum().backward()
            f = keep['f']; cam = F.relu((f.grad.mean((2, 3), keepdim=True) * f).sum(1, keepdim=True)).detach().float()
            maps['cam'] = F.interpolate(cam, size=224, mode='bilinear', align_corners=False)[:, 0]
        with torch.no_grad():
            if hasattr(model, 'leaf_map') and getattr(model, 'mode', 'none') != 'none':
                maps['map'] = model.leaf_map(x, size=(224, 224))[:, 0].float()
            if getattr(model, 'lesion14', 0):
                _, a = lesion_weights(model, x)
                maps['lesion'] = F.interpolate(a[:, None], size=224, mode='bilinear', align_corners=False)[:, 0]
        for name, mp in maps.items():
            tot = mp.sum((1, 2)).clamp_min(1e-8)
            out.setdefault(name + '_border', []).extend(((mp * border).sum((1, 2)) / tot).tolist())
            out.setdefault(name + '_leaf', []).extend(float((mp[j] * (mk[j] > 0.5)).sum() / tot[j]) for j in range(len(mk)) if mk[j] is not None)
        out.setdefault('leaf_area', []).extend(float((mk[j] > 0.5).float().mean()) for j in range(len(mk)) if mk[j] is not None)
    if h is not None:
        h.remove()
    model.zero_grad(set_to_none=True)
    return {k: float(np.mean(v)) * 100 if v else float('nan') for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--device', default='cuda')
    ap.add_argument('--splits', default=''); ap.add_argument('--seeds', default='42,43,44')
    ap.add_argument('--models', default=','.join(MODELS)); ap.add_argument('--out', default='final_reliability.csv')
    a = ap.parse_args()
    vb.import_torch()
    data = HERE / 'data'
    man = vb.read_manifest(data); folds = vb.read_folds(data, man)
    splits = a.splits.split(',') if a.splits else [c for st in (1, 2, 3) for c, _ in vb.STAGES[st]]
    masks = mask_index(data); rel = []
    outf = HERE / 'results' / 'external' / (a.out if not a.limit else 'final_reliability_dryrun.csv')
    seeds = [int(s) for s in a.seeds.split(',')]
    for col in splits:
        te = vb.test_rows(man, folds, col)
        if a.limit:
            te = te.sample(min(a.limit, len(te)), random_state=0).reset_index(drop=True)
        classes = folds[col]['classes']; y = te.label.map({c: i for i, c in enumerate(classes)}).values
        paths = [str(data / p) for p in te.img_path]
        key = vb.train_key(man, col); indomain = 'indomain' in col
        va = man[(man[col] == 'val') & man.label.isin(set(classes))]
        if a.limit:
            va = va.sample(min(a.limit, len(va)), random_state=0)
        yv = va.label.map({c: i for i, c in enumerate(classes)}).values
        vpaths = [str(data / p) for p in va.img_path]
        cam = te.sample(min(N_CAM, len(te)), random_state=0)
        cpaths, cmasks = [str(data / p) for p in cam.img_path], [masks.get(h, '') for h in cam.md5]
        for seed in ([42] if indomain else seeds):
            for tag in a.models.split(','):
                vb.set_model(tag)
                meta, pt = vb.find_trained(key, seed, HERE / 'results' / tag / 'checkpoints')
                if pt is None:
                    print(f'no checkpoint: {tag} {col} s{seed}', flush=True); continue
                c = torch.load(pt, map_location='cpu', weights_only=False)
                assert c['classes'] == classes, (tag, col)
                vb.set_species(classes)      # crop map of the crop -> disease head
                model = vb.build_model(len(classes), pretrained=False)[0]
                model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c['state_dict'].items()})
                model.to(a.device)
                P = probs(model, paths, c['mean'], c['std'], a.device)
                T = fit_temperature(probs(model, vpaths, c['mean'], c['std'], a.device), yv) if len(yv) else 1.0
                r0, r1 = reliability(P, y), reliability(scale(P, T), y)
                rel.append(dict(model=tag, split=col, seed=seed, kind='indomain' if indomain else ('lodo' if 'lodo' in col else 'xfer'),
                                n=len(y), macro_f1=vb.scores(y, P)[0]['macro_f1'] * 100, temperature=T, **r0,
                                ece_cal=r1['ece'], brier_cal=r1['brier'], mean_conf_cal=r1['mean_conf'], risk80_cal=r1['risk80'],
                                risk50_cal=r1['risk50'], **shares(model, tag, cpaths, cmasks, c['mean'], c['std'], a.device)))
                pd.DataFrame(rel).to_csv(outf, index=False)
                print(f'{col} s{seed} {tag}: acc {r0["acc"]:.1f} conf {r0["mean_conf"]:.1f} ECE {r0["ece"]:.3f}', flush=True)
                del model; torch.cuda.empty_cache()
    r = pd.DataFrame(rel)
    cols = [c for c in ['acc', 'mean_conf', 'ece', 'ece_cal', 'brier', 'risk80', 'risk50', 'temperature', 'cam_border', 'cam_leaf',
                        'map_border', 'map_leaf', 'lesion_border', 'lesion_leaf', 'leaf_area'] if c in r]
    print('\n===== mean over runs =====\n' + r.assign(kind=r.kind.where(r.kind == 'indomain', 'cross')).groupby(['kind', 'model'])[cols].mean().round(3).to_string())


if __name__ == '__main__':
    main()
