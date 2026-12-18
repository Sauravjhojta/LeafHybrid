"""Explanation evaluation of the final model (requested 2026-11-20): faithfulness, localization, stability. Evaluation only.

For diseased test photographs of each held-out dataset, the leave-one-dataset-out checkpoint that never saw that dataset
(seed 42) explains its own predicted class. Maps (224 x 224, the centre crop the model sees):
    lesion  = lesion-pooling weights a_i of the final model          (ours)
    leaf    = leaf weights w_i of the final model
    gradcam = Grad-CAM of the final model, predicted class, last stage
    random  = random 14 x 14 token map upsampled like the others      (chance baseline, same smoothness)
    gradcam_backbone / random_backbone = the same for TinyViT-11M + recipe (no lesion pooling), on its own predictions

A. Faithfulness (each map tested on the model that produced it; target = class predicted on the clean image):
    deletion:  replace the top k% pixels of the map by a heavily blurred copy of the image (Gaussian sigma 12 px), k = 0..100;
               record P(target). A faithful map makes the probability fall fast (low area under the curve).
    insertion: start from the blurred image and restore the top k% pixels; a faithful map makes P(target) rise fast (high AUC).
    AUC = mean probability over k = 0, 10, ..., 100 (trapezoid); also reported for k = 10..50 as requested.
B. Localization on the hand-painted lesion masks: map binarized at its top 10 / 20 / 30% of pixels ->
    IoU, precision TP/(TP+FP), recall TP/(TP+FN); threshold-free pixel average precision.
C. Stability: the same photograph slightly changed (brightness/contrast +-10%, Gaussian noise sigma 0.03, JPEG quality 60,
    horizontal flip (map flipped back), shift by 8 px (map shifted back, compared on the overlap)): Spearman rank correlation and
    top-20% IoU between the explanation of the original and of the changed photo; prediction kept or not.
Usage: python external/explain_eval.py [--per-source 300] [--device cuda] [--max-images N]
Output: results/external/explain_faith.csv, explain_loc.csv, explain_stab.csv and printed summary"""
import argparse, io, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'external'))
import vit_baselines as vb
from eval_checks import mask_index, last_stage
from final_checks import lesion_weights
from lesion_localization import crop224, hand_masks, LODO, LES, FINAL, BASE
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF

KS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
up = lambda t: F.interpolate(t, size=224, mode='bilinear', align_corners=False)[:, 0]


def gradcam(model, x, target=None):
    keep = {}
    def grab(m, i, o):
        if o.requires_grad:
            o.retain_grad(); keep['f'] = o
    h = last_stage(model).register_forward_hook(grab)
    with torch.enable_grad():
        model.zero_grad(set_to_none=True)
        out = model(x).float()
        t = out.argmax(1) if target is None else target
        out.gather(1, t[:, None]).sum().backward()
    h.remove()
    f = keep['f']; cam = F.relu((f.grad.mean((2, 3), keepdim=True) * f).sum(1, keepdim=True)).detach().float()
    model.zero_grad(set_to_none=True)
    return up(cam)


def maps(model, tag, x, gen):
    out = {}
    if tag == FINAL:
        with torch.no_grad():
            w, a = lesion_weights(model, x)
        out['lesion'] = up(a[:, None]); out['leaf'] = up(w[:, None]); out['gradcam'] = gradcam(model, x)
        out['random'] = up(torch.rand(x.shape[0], 1, 14, 14, generator=gen).to(x.device))
    else:
        out['gradcam_backbone'] = gradcam(model, x)
        out['random_backbone'] = up(torch.rand(x.shape[0], 1, 14, 14, generator=gen).to(x.device))
    return out


def topk_masks(m, ks, jitter):
    """m: 224 x 224 map -> stack of boolean masks (len(ks) x 224 x 224) of its top k% pixels (ties broken by tiny jitter)."""
    v = (m / m.max().clamp_min(1e-12) + 1e-6 * jitter).flatten()
    order = torch.argsort(v, descending=True)
    rank = torch.empty_like(order); rank[order] = torch.arange(order.numel(), device=m.device)
    n = v.numel()
    return torch.stack([(rank < round(n * k / 100)).view(224, 224) for k in ks])


def auc(probs, ks):
    tz = getattr(np, "trapezoid", None) or np.trapz
    return float(tz(probs, ks) / (ks[-1] - ks[0]))


def ap_score(scores, labels):
    """Average precision of pixel scores against a boolean lesion mask."""
    s = scores.flatten().cpu().numpy(); y = labels.flatten().cpu().numpy().astype(bool)
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-s); y = y[o]; tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def spearman(a, b):
    ra = torch.argsort(torch.argsort(a.flatten())).float(); rb = torch.argsort(torch.argsort(b.flatten())).float()
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp_min(1e-8))


def top_iou(a, b, k=20):
    ma, mb = topk_masks(a, [k], torch.zeros_like(a))[0], topk_masks(b, [k], torch.zeros_like(b))[0]
    return float((ma & mb).sum() / (ma | mb).sum().clamp_min(1))


def perturbations(im):
    """(name, changed PIL image, function that maps the changed image's map back to the original frame or None, valid region)."""
    out = [('brightness+10%', TF.adjust_brightness(im, 1.1), None), ('contrast-10%', TF.adjust_contrast(im, 0.9), None)]
    a = np.asarray(im, np.float32) / 255
    rng = np.random.default_rng(0)
    out.append(('noise', Image.fromarray((np.clip(a + rng.normal(0, 0.03, a.shape), 0, 1) * 255).astype(np.uint8)), None))
    b = io.BytesIO(); im.save(b, 'JPEG', quality=60); b.seek(0)
    out.append(('jpeg60', Image.open(b).convert('RGB'), None))
    out.append(('flip', TF.hflip(im), 'flip'))
    out.append(('shift8', TF.affine(im, angle=0, translate=(8, 8), scale=1, shear=0), 'shift'))
    return out


def main():
    global FINAL
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--per-source', type=int, default=300, help='diseased test photos per held-out dataset (hand-labelled ones always included)')
    ap.add_argument('--stab-per-source', type=int, default=100)
    ap.add_argument('--max-images', type=int, default=0)
    ap.add_argument('--model', default=FINAL, help='LeafHybrid variant whose lesion weights are explained')
    ap.add_argument('--suffix', default='', help='output files explain_*<suffix>.csv')
    ap.add_argument('--no-stab', action='store_true')
    a = ap.parse_args()
    FINAL = a.model
    vb.import_torch(); torch.manual_seed(0)
    data = HERE / 'data'; man = vb.read_manifest(data); folds = vb.read_folds(data, man); masks = mask_index(data)
    hand = hand_masks(); lset = set(pd.read_csv(LES / 'lesion_label_set.csv', dtype={'md5': str}).md5)
    faith, loc, stab = [], [], []
    gen = torch.Generator().manual_seed(0)
    out = HERE / 'results' / 'external'
    for src, col in LODO.items():
        te = vb.test_rows(man, folds, col)
        te = te[(te.source == src) & ~te.label.str.endswith('healthy')].drop_duplicates('md5')
        labelled = te[te.md5.isin(lset)]
        rest = te[~te.md5.isin(lset)]
        imgs = pd.concat([labelled, rest.sample(max(0, min(a.per_source - len(labelled), len(rest))), random_state=2)])
        if a.max_images:
            imgs = imgs.head(a.max_images)
        stab_ids = set() if a.no_stab else set(imgs.sample(min(a.stab_per_source, len(imgs)), random_state=3).md5)
        classes = folds[col]['classes']; key = vb.train_key(man, col)
        models = {}
        for tag in (FINAL, BASE):
            vb.set_model(tag)
            meta, pt = vb.find_trained(key, 42, HERE / 'results' / tag / 'checkpoints')
            c = torch.load(pt, map_location='cpu', weights_only=False); vb.set_species(classes)
            m = vb.build_model(len(classes), pretrained=False)[0]
            m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c['state_dict'].items()})
            m = m.to(a.device).eval()
            with torch.no_grad():
                m(torch.zeros(1, 3, 224, 224, device=a.device))
            models[tag] = (m, T.Normalize(c['mean'], c['std']))
        for r in imgs.itertuples():
            im = crop224(Image.open(data / r.img_path).convert('RGB'))
            x01 = T.ToTensor()(im)
            blur = TF.gaussian_blur(x01, kernel_size=73, sigma=12.0)
            for tag, (m, norm) in models.items():
                x = norm(x01)[None].to(a.device); xb = norm(blur)[None].to(a.device)
                with torch.no_grad():
                    p0 = torch.softmax(m(x).float(), 1)[0]
                tgt = int(p0.argmax()); correct = classes[tgt] == r.label
                mp = {k: v[0] for k, v in maps(m, tag, x, gen).items()}
                jitter = torch.rand(224, 224, generator=gen).to(a.device)
                for mname, v in mp.items():
                    M = topk_masks(v, KS, jitter)[:, None].float()                       # K x 1 x 224 x 224
                    dele = x * (1 - M) + xb * M; ins = xb * (1 - M) + x * M
                    with torch.no_grad():
                        pd_ = torch.softmax(m(dele).float(), 1)[:, tgt].cpu().numpy()
                        pi_ = torch.softmax(m(ins).float(), 1)[:, tgt].cpu().numpy()
                    faith.append(dict(md5=r.md5, source=src, label=r.label, model=tag, map=mname, correct=correct, p_clean=float(p0[tgt]),
                                      **{f'del_{k}': float(p) for k, p in zip(KS, pd_)}, **{f'ins_{k}': float(p) for k, p in zip(KS, pi_)},
                                      del_auc=auc(pd_, KS), ins_auc=auc(pi_, KS), del_auc_10_50=float(np.mean(pd_[1:6])),
                                      ins_auc_10_50=float(np.mean(pi_[1:6]))))
                    # B. localization on the hand-painted lesions
                    if r.md5 in hand and hand[r.md5] is not None:
                        g = hand[r.md5].resize(Image.open(data / r.img_path).size, Image.NEAREST)
                        les = torch.from_numpy(np.asarray(crop224(g, True)) > 127).to(a.device)
                        if les.sum() >= 20:
                            row = dict(md5=r.md5, source=src, model=tag, map=mname, lesion_share=float(les.float().mean()) * 100, ap=ap_score(v, les))
                            for k in (10, 20, 30):
                                b = topk_masks(v, [k], jitter)[0]
                                tp = float((b & les).sum()); fp = float((b & ~les).sum()); fn = float((~b & les).sum())
                                row.update({f'iou_{k}': tp / max(1, tp + fp + fn), f'prec_{k}': tp / max(1, tp + fp), f'rec_{k}': tp / max(1, tp + fn)})
                            loc.append(row)
                # C. stability
                if r.md5 in stab_ids:
                    for pname, im2, back in perturbations(im):
                        x2 = norm(T.ToTensor()(im2))[None].to(a.device)
                        with torch.no_grad():
                            same = int(torch.softmax(m(x2).float(), 1)[0].argmax()) == tgt
                        mp2 = {k: v[0] for k, v in maps(m, tag, x2, gen).items() if not k.startswith('random')}
                        for mname, v2 in mp2.items():
                            v1 = mp[mname]
                            if back == 'flip':
                                v2 = torch.flip(v2, dims=[1])
                            if back == 'shift':          # changed photo content moved by (+8, +8): compare on the overlap
                                v1, v2 = v1[:-8, :-8], v2[8:, 8:]
                            stab.append(dict(md5=r.md5, source=src, model=tag, map=mname, change=pname, same_prediction=same,
                                             spearman=spearman(v1, v2), top20_iou=top_iou(v1.contiguous(), v2.contiguous()) if back != 'shift'
                                             else top_iou(F.pad(v1, (0, 8, 0, 8)), F.pad(v2, (0, 8, 0, 8)))))
        print(f'{src}: {len(imgs)} photos | faith rows {len(faith)} | loc rows {len(loc)} | stab rows {len(stab)}', flush=True)
        pd.DataFrame(faith).to_csv(out / f'explain_faith{a.suffix}.csv', index=False)
        pd.DataFrame(loc).to_csv(out / f'explain_loc{a.suffix}.csv', index=False)
        pd.DataFrame(stab).to_csv(out / f'explain_stab{a.suffix}.csv', index=False)

    f = pd.DataFrame(faith)
    print('\n===== A. faithfulness: mean P(target); deletion lower = more faithful, insertion higher = more faithful =====')
    cols = ['del_auc', 'del_auc_10_50', 'ins_auc', 'ins_auc_10_50'] + [f'del_{k}' for k in (10, 20, 30, 40, 50)]
    print(f.groupby(['model', 'map'])[cols].mean().round(3).to_string())
    from scipy.stats import wilcoxon
    fin = f[f.model == FINAL].pivot_table(index='md5', columns='map', values=['del_auc', 'ins_auc'])
    for other in ('gradcam', 'leaf', 'random'):
        for metric in ('del_auc', 'ins_auc'):
            d = (fin[metric]['lesion'] - fin[metric][other]).dropna()
            print(f'lesion vs {other:8s} {metric}: mean diff {d.mean():+.3f}, lesion better in {int(((d < 0) if metric == "del_auc" else (d > 0)).sum())}/{len(d)}, '
                  f'Wilcoxon p {wilcoxon(d).pvalue:.2g}')
    if loc:
        l = pd.DataFrame(loc)
        print('\n===== B. localization on hand-painted lesions (mean over photos) =====')
        print(l.groupby(['model', 'map'])[['ap', 'iou_10', 'prec_10', 'rec_10', 'iou_20', 'prec_20', 'rec_20', 'iou_30', 'prec_30', 'rec_30']].mean().round(3).to_string())
        print(f'photos: {l.md5.nunique()}, mean lesion share of the crop {l.drop_duplicates("md5").lesion_share.mean():.1f}%')
    if stab:
        s = pd.DataFrame(stab)
        print('\n===== C. stability (mean Spearman / top-20% IoU between original and changed photo) =====')
        print(s.groupby(['model', 'map', 'change'])[['spearman', 'top20_iou', 'same_prediction']].mean().round(3).unstack('change').to_string())


if __name__ == '__main__':
    main()
