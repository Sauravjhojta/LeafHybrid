"""Issue 3: does lesion pooling look at the symptoms?

For diseased test images of each held-out dataset, the leave-one-dataset-out model that never saw that dataset (seed 42) is
asked where it looks, and the maps are compared with lesion masks:
  maps:   lesion pooling weights a_i (final model), leaf weights w_i (final model), Grad-CAM of the final model,
          Grad-CAM of the backbone with the recipe (TinyViT-11M-BGF-V3, no lesion pooling)
  masks:  hand   = painted lesions (mask_gt/lesion/lesion_labels.json from lesion_labeller.html), when present
          proxy  = discoloured leaf pixels: inside the leaf mask, colour difference (CIE76 in Lab) > --de from the leaf's
                   typical green; a rough stand-in, reported separately and checked against the hand masks
  scores per image (224 x 224 centre crop, as the model sees it):
          on_lesion  share of the map's mass on lesion pixels
          lift       on_lesion / lesion share of the leaf (1 = no preference for lesions inside the leaf)
          hit        pointing game: the map's maximum lies on a lesion (8 px tolerance)
Usage: python external/lesion_localization.py [--device cuda] [--proxy-per-source 150] [--de 22]
Output: results/external/lesion_localization.csv (per image) and printed summary"""
import argparse, base64, io, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'external'))
import vit_baselines as vb
from eval_checks import mask_index, last_stage
from final_checks import lesion_weights
from PIL import Image, ImageFilter

FINAL, BASE = 'LeafHybrid-11M-B-LESCROP', 'TinyViT-11M-BGF-V3'
LODO = {'plantdoc': 'split_lodo_plantdoc', 'plantcity': 'split_lodo_plantcity', 'plantvillage': 'split_lodo_plantvillage'}
LES = HERE / 'mask_gt' / 'lesion'


def crop224(im, nearest=False):
    import torchvision.transforms as T
    mode = T.InterpolationMode.NEAREST if nearest else T.InterpolationMode.BILINEAR
    return T.CenterCrop(224)(T.Resize(256, interpolation=mode)(im))


def rgb2lab(rgb):
    """sRGB in [0, 1] -> CIE Lab (D65), standard formulas."""
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def proxy_mask(im, leaf, de):
    """Discoloured leaf pixels: Lab distance from the median colour of the clearly green leaf pixels."""
    a = np.asarray(im.convert('RGB'), np.float32) / 255; L = np.asarray(leaf) > 127
    lab = rgb2lab(a); hsv = np.asarray(im.convert('HSV'), np.float32)
    green = L & (hsv[..., 0] > 40) & (hsv[..., 0] < 120) & (hsv[..., 1] > 50)
    if green.sum() < 50 or L.sum() < 200:
        return None
    ref = np.median(lab[green], 0)
    d = np.sqrt(((lab - ref) ** 2).sum(-1))
    m = Image.fromarray(((d > de) & L).astype(np.uint8) * 255).filter(ImageFilter.MedianFilter(5))
    return m


def hand_masks():
    f = LES / 'lesion_labels.json'
    if not f.exists():
        return {}
    out = {}
    for md5, r in json.load(open(f)).items():
        if r.get('skip'):
            continue
        if r.get('mask'):
            m = Image.open(io.BytesIO(base64.b64decode(r['mask'].split(',', 1)[1]))).split()[-1]   # alpha channel = painted
            out[md5] = m.point(lambda v: 255 if v > 0 else 0)
        elif r.get('none'):
            out[md5] = None          # labelled, no visible lesion: not scored
    return out


def maps_for(model, tag, x):
    """224 x 224 maps (B x 224 x 224) for one batch."""
    out = {}
    keep = {}
    def grab(m, i, o):
        if o.requires_grad:
            o.retain_grad(); keep['f'] = o
    h = last_stage(model).register_forward_hook(grab)
    with torch.enable_grad():
        model.zero_grad(set_to_none=True)
        model(x).float().max(1).values.sum().backward()
    h.remove()
    f = keep['f']; cam = F.relu((f.grad.mean((2, 3), keepdim=True) * f).sum(1, keepdim=True)).detach().float()
    up = lambda t: F.interpolate(t, size=224, mode='bilinear', align_corners=False)[:, 0]
    out[f'gradcam_{"final" if tag == FINAL else "backbone"}'] = up(cam)
    if tag == FINAL:
        with torch.no_grad():
            w, a = lesion_weights(model, x)
        out['lesion_weights'] = up(a[:, None]); out['leaf_weights'] = up(w[:, None])
    model.zero_grad(set_to_none=True)
    return out


def score(mp, les, leaf):
    """mp, les, leaf: 224 x 224 tensors (les, leaf boolean)."""
    tot = mp.sum().clamp_min(1e-8); on = float((mp * les).sum() / tot)
    base = float(les.sum() / leaf.sum().clamp_min(1)) if leaf is not None and leaf.any() else float(les.float().mean())
    r = 8; ldil = F.max_pool2d(les[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0
    k = int(torch.argmax(mp)); hit = bool(ldil.flatten()[k])
    return dict(on_lesion=on * 100, lesion_share=base * 100, lift=on / max(base, 1e-6), hit=hit)


def main():
    global FINAL
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--proxy-per-source', type=int, default=150); ap.add_argument('--de', type=float, default=22.0)
    ap.add_argument('--max-images', type=int, default=0, help='per source, for a quick test')
    ap.add_argument('--model', default=FINAL); ap.add_argument('--suffix', default='')
    a = ap.parse_args()
    FINAL = a.model
    vb.import_torch()
    data = HERE / 'data'
    man = vb.read_manifest(data); folds = vb.read_folds(data, man); masks = mask_index(data)
    hand = hand_masks()
    lset = pd.read_csv(LES / 'lesion_label_set.csv', dtype={'md5': str})
    rows, agree = [], []
    import torchvision.transforms as T
    for src, col in LODO.items():
        te = vb.test_rows(man, folds, col)
        te = te[(te.source == src) & ~te.label.str.endswith('healthy')].drop_duplicates('md5')
        te = te[te.md5.isin(set(masks))]
        extra = te[~te.md5.isin(set(lset.md5))].sample(min(a.proxy_per_source, len(te)), random_state=1)
        imgs = pd.concat([te[te.md5.isin(set(lset.md5))], extra]).drop_duplicates('md5')
        if a.max_images:
            imgs = imgs.head(a.max_images)
        classes = folds[col]['classes']; key = vb.train_key(man, col)
        models = {}
        for tag in (FINAL, BASE):
            vb.set_model(tag)
            meta, pt = vb.find_trained(key, 42, HERE / 'results' / tag / 'checkpoints')
            c = torch.load(pt, map_location='cpu', weights_only=False)
            vb.set_species(classes)
            m = vb.build_model(len(classes), pretrained=False)[0]
            m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c['state_dict'].items()})
            m = m.to(a.device).eval()
            with torch.no_grad():          # fills TinyViT's eval-mode attention-bias cache without a graph
                m(torch.zeros(1, 3, 224, 224, device=a.device))
            models[tag] = (m, T.Normalize(c['mean'], c['std']))
        for r in imgs.itertuples():
            im = Image.open(data / r.img_path).convert('RGB')
            im.thumbnail((512, 512), Image.BILINEAR)     # the model sees 224 x 224 anyway; keeps the colour proxy fast
            leaf_im = Image.open(masks[r.md5]).convert('L').resize(im.size, Image.NEAREST)
            gts = {}
            pm = proxy_mask(im, leaf_im, a.de)
            if pm is not None:
                gts['proxy'] = pm
            if r.md5 in hand and hand[r.md5] is not None:
                gts['hand'] = hand[r.md5].resize(im.size, Image.NEAREST)
            if not gts:
                continue
            leaf = torch.from_numpy(np.asarray(crop224(leaf_im, True)) > 127).to(a.device)
            if 'proxy' in gts and 'hand' in gts:        # how well does the colour proxy match the painted lesions?
                ph = np.asarray(crop224(gts['hand'], True)) > 127; pp = np.asarray(crop224(gts['proxy'], True)) > 127
                inter = (ph & pp).sum()
                agree.append(dict(md5=r.md5, source=src, iou=inter / max(1, (ph | pp).sum()), precision=inter / max(1, pp.sum()),
                                  recall=inter / max(1, ph.sum())))
            x = T.ToTensor()(crop224(im))
            mp = {}
            for tag, (m, norm) in models.items():
                mp.update({k: v[0] for k, v in maps_for(m, tag, norm(x)[None].to(a.device)).items()})
            for gname, g in gts.items():
                les = torch.from_numpy(np.asarray(crop224(g, True)) > 127).to(a.device)
                if les.sum() < 20:
                    continue
                for mname, v in mp.items():
                    rows.append(dict(md5=r.md5, source=src, label=r.label, masks=gname, map=mname, in_hand_set=r.md5 in set(lset.md5),
                                     **score(v, les, leaf)))
        print(f'{src}: {len(imgs)} images, {len(rows)} rows so far', flush=True)
        pd.DataFrame(rows).to_csv(HERE / 'results' / 'external' / f'lesion_localization{a.suffix}.csv', index=False)
    if agree:
        g = pd.DataFrame(agree); g.to_csv(HERE / 'results' / 'external' / f'lesion_proxy_vs_hand{a.suffix}.csv', index=False)
        print('\n===== colour proxy vs hand-painted lesions (224 crop, per image, median) =====')
        print(g.groupby('source')[['iou', 'precision', 'recall']].median().round(3).to_string())
        print(f'all: IoU {g.iou.median():.3f}, precision {g.precision.median():.3f}, recall {g.recall.median():.3f} (n={len(g)})')
    r = pd.DataFrame(rows)
    print('\n===== mean over images (on_lesion %, lesion share of the leaf %, lift, pointing-game hit %) =====')
    s = r.groupby(['masks', 'map']).agg(images=('md5', 'nunique'), on_lesion=('on_lesion', 'mean'), lesion_share=('lesion_share', 'mean'),
                                      lift=('lift', 'median'), hit=('hit', 'mean'))
    s['hit'] *= 100
    print(s.round(2).to_string())
    print('\nby source (proxy):\n' + r[r['masks'] == 'proxy'].groupby(['source', 'map']).lift.median().unstack().round(2).to_string())


if __name__ == '__main__':
    main()
