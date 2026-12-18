"""Issue 5: corruption robustness of the final model against its references (evaluation only, saved checkpoints).

Nine realistic degradations of field photos, three severities each (ImageNet-C style, applied at 224 x 224):
  gaussian_noise (sensor noise), gaussian_blur (defocus), motion_blur (hand shake), jpeg (messaging-app compression),
  bright (over-exposure), dark (low light), contrast (overcast / glare), haze (fog, dirty lens), lowres (cheap camera, distance).
Every model sees exactly the same corrupted images (fixed sample of up to --n test images per split, fixed noise seeds).
Runs: the 9 leave-one-dataset-out runs (seeds 42-44) and the 3 in-domain runs (seed 42).
Models: plain TinyViT-11M, + recipe, LeafHybrid-11M, final model, DINOv2-B.
Usage (GPU job): python external/corruption_eval.py [--n 1500] [--splits a,b] [--models a,b]
Output: results/external/corruption.csv (one row per model, run, corruption, severity)"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import vit_baselines as vb
from PIL import Image

MODELS = ['TinyViT-11M', 'TinyViT-11M-BGF-V3', 'LeafHybrid-11M', 'LeafHybrid-11M-B-LESCROP', 'DINOv2-ViT-B14']
SEV = {'gaussian_noise': [0.04, 0.08, 0.12], 'gaussian_blur': [1.0, 2.0, 3.0], 'motion_blur': [5, 9, 13],
       'jpeg': [30, 15, 8], 'bright': [0.2, 0.35, 0.5], 'dark': [0.6, 0.4, 0.25], 'contrast': [0.6, 0.4, 0.25],
       'haze': [0.25, 0.4, 0.55], 'lowres': [112, 72, 48]}


def load_uint8(paths, workers=8):
    import torchvision.transforms as T
    tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.PILToTensor()])
    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(paths)
        def __getitem__(self, i): return tf(Image.open(paths[i]).convert('RGB'))
    return torch.cat(list(torch.utils.data.DataLoader(DS(), batch_size=128, num_workers=workers)))


def jpeg(xu8, q):
    from torchvision.io import encode_jpeg, decode_jpeg
    return torch.stack([decode_jpeg(encode_jpeg(x, quality=int(q))) for x in xu8])


def gauss_kernel(sigma):
    r = int(np.ceil(3 * sigma)); t = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2)); return k / k.sum()


def corrupt(x, name, s, gen):
    """x: B x 3 x 224 x 224 float in [0, 1] on the GPU."""
    if name == 'gaussian_noise':
        return (x + s * torch.randn(x.shape, generator=gen, device=x.device)).clamp(0, 1)
    if name == 'gaussian_blur':
        k = gauss_kernel(s).to(x.device); r = len(k) // 2
        y = F.conv2d(F.pad(x, (r, r, 0, 0), mode='reflect'), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
        return F.conv2d(F.pad(y, (0, 0, r, r), mode='reflect'), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
    if name == 'motion_blur':
        k = torch.full((int(s),), 1.0 / int(s), device=x.device); r = len(k) // 2
        return F.conv2d(F.pad(x, (r, r, 0, 0), mode='reflect'), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    if name == 'bright':
        return (x + s).clamp(0, 1)
    if name == 'dark':
        return x * s
    if name == 'contrast':
        m = x.mean((1, 2, 3), keepdim=True); return ((x - m) * s + m).clamp(0, 1)
    if name == 'haze':
        return x * (1 - s) + s * 0.85
    if name == 'lowres':
        return F.interpolate(F.interpolate(x, size=int(s), mode='area'), size=224, mode='bilinear', align_corners=False).clamp(0, 1)
    raise ValueError(name)


@torch.no_grad()
def predict(model, xu8, mean, std, device, cond=None, bs=250):
    mean = torch.tensor(mean, device=device).view(1, 3, 1, 1); std = torch.tensor(std, device=device).view(1, 3, 1, 1)
    gen = torch.Generator(device=device); gen.manual_seed(1234)
    out = []
    for i in range(0, len(xu8), bs):
        x = xu8[i:i + bs].to(device).float() / 255
        if cond is not None and cond[0] != 'jpeg':
            x = corrupt(x, cond[0], cond[1], gen)
        with torch.autocast('cuda', dtype=torch.float16, enabled=device != 'cpu'):
            out.append(model((x - mean) / std).float().softmax(1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1500); ap.add_argument('--device', default='cuda')
    ap.add_argument('--splits', default='split_lodo_plantvillage,split_lodo_plantcity,split_lodo_plantdoc,split_indomain,split_indomain_plantcity,split_indomain_plantdoc')
    ap.add_argument('--seeds', default='42,43,44'); ap.add_argument('--models', default=','.join(MODELS))
    ap.add_argument('--out', default='corruption.csv')
    a = ap.parse_args()
    vb.import_torch()
    data = HERE / 'data'
    man = vb.read_manifest(data); folds = vb.read_folds(data, man)
    outf = HERE / 'results' / 'external' / (a.out if a.n >= 500 else 'corruption_dryrun.csv')
    rows = []
    for col in a.splits.split(','):
        te = vb.test_rows(man, folds, col)
        te = te.sample(min(a.n, len(te)), random_state=0).reset_index(drop=True)
        classes = folds[col]['classes']; y = te.label.map({c: i for i, c in enumerate(classes)}).values
        xu8 = load_uint8([str(data / p) for p in te.img_path])
        jp = {q: jpeg(xu8, q) for q in SEV['jpeg']}
        key = vb.train_key(man, col)
        for seed in ([42] if 'indomain' in col else [int(s) for s in a.seeds.split(',')]):
            for tag in a.models.split(','):
                vb.set_model(tag)
                meta, pt = vb.find_trained(key, seed, HERE / 'results' / tag / 'checkpoints')
                if pt is None:
                    print(f'no checkpoint: {tag} {col} s{seed}', flush=True); continue
                c = torch.load(pt, map_location='cpu', weights_only=False)
                assert c['classes'] == classes
                vb.set_species(classes)      # crop map of the crop -> disease head
                model = vb.build_model(len(classes), pretrained=False)[0]
                model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c['state_dict'].items()})
                model.to(a.device).eval()
                conds = [('clean', 0, 0)] + [(n, s, k + 1) for n, ss in SEV.items() for k, s in enumerate(ss)]
                for name, s, lev in conds:
                    if name == 'jpeg':
                        P = predict(model, jp[s], c['mean'], c['std'], a.device)
                    else:
                        P = predict(model, xu8, c['mean'], c['std'], a.device, None if name == 'clean' else (name, s))
                    sc = vb.scores(y, P)[0]
                    rows.append(dict(model=tag, split=col, seed=seed, kind='indomain' if 'indomain' in col else 'lodo', corruption=name,
                                     severity=lev, param=s, n=len(y), acc=sc['acc'] * 100, macro_f1=sc['macro_f1'] * 100))
                pd.DataFrame(rows).to_csv(outf, index=False)
                r = pd.DataFrame(rows); r = r[(r.model == tag) & (r.split == col) & (r.seed == seed)]
                print(f'{col} s{seed} {tag}: clean {r[r.corruption == "clean"].macro_f1.iloc[0]:.1f}  corrupted mean '
                      f'{r[r.corruption != "clean"].macro_f1.mean():.1f}', flush=True)
                del model; torch.cuda.empty_cache()
    r = pd.DataFrame(rows)
    clean = r[r.corruption == 'clean'].set_index(['model', 'split', 'seed']).macro_f1
    r = r[r.corruption != 'clean'].join(clean.rename('clean'), on=['model', 'split', 'seed'])
    r['retained'] = r.macro_f1 / r.clean * 100
    print('\n===== macro-F1 under corruption (mean over runs and severities) and share of clean score kept =====')
    print(r.groupby(['kind', 'model'])[['clean', 'macro_f1', 'retained']].mean().round(1).to_string())
    print(r.groupby(['corruption', 'model']).retained.mean().unstack().round(1).to_string())


if __name__ == '__main__':
    main()
