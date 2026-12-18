"""Whole-plant masks of the field photos (E3 of the leaf-mask ablation, 2026-11-21). Needs transformers (see requirements-masks.txt).

The leaf masks (data/masks_v3) keep one leaf; the multi-leaf masks (data/masks_dsal/*_fg) keep the near leaf-coloured SAM
segments. A whole-plant mask keeps the whole plant in the foreground, stems, fruit and lesions included:
  1. Depth Anything V2 (Large) relative depth at 512 px (long side), 0..255, 255 = closest (as dsal_masks.py)
  2. foreground = depth >= Otsu threshold of the depth histogram (near vs far)
  3. drop clearly non-plant pixels: grey / white / black (saturation < 25 or value < 25 / > 245 with saturation < 40):
     sky, paper, overlaid text, black borders
  4. clean-up: closing + opening (5 px), holes filled, components smaller than 2% of the image dropped
  5. accepted when 5% <= area <= 95% and at least 30% of the mask is plant-coloured (hue 20..170 deg, saturation >= 38)
Output: data/masks_plant/{md5}.png and index.csv (img_path, md5, source, label, ok, area, green) in the mask_v3 format.
Usage: python plant_masks.py [--sources plantcity,plantdoc] [--limit N] [--device cuda]"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'; OUT = DATA / 'masks_plant'
DEPTH_ID = 'depth-anything/Depth-Anything-V2-Large-hf'
WORK = 512


def otsu(v):
    h = np.bincount(v.ravel(), minlength=256).astype(np.float64); p = h / h.sum()
    w = np.cumsum(p); mu = np.cumsum(p * np.arange(256)); mt = mu[-1]
    s = (mt * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return int(np.argmax(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sources', default='plantcity,plantdoc'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    import torch
    from scipy import ndimage as ndi
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    dproc = AutoImageProcessor.from_pretrained(DEPTH_ID)
    dmodel = AutoModelForDepthEstimation.from_pretrained(DEPTH_ID).to(a.device).eval()
    man = pd.read_csv(DATA / 'manifest_master.csv', dtype={'md5': str})
    rows = man[man.source.isin(a.sources.split(','))].drop_duplicates('md5')
    if a.limit:
        rows = rows.sample(min(a.limit, len(rows)), random_state=0)
    OUT.mkdir(exist_ok=True); out = []; t0 = time.time()
    st = np.ones((5, 5), bool)
    for k, r in enumerate(rows.itertuples()):
        im = Image.open(DATA / r.img_path).convert('RGB'); W0, H0 = im.size
        s = WORK / max(im.size)
        if s < 1:
            im = im.resize((round(W0 * s), round(H0 * s)), Image.BILINEAR)
        with torch.no_grad():
            x = dproc(images=im, return_tensors='pt').to(a.device)
            d = dmodel(**x).predicted_depth
            d = torch.nn.functional.interpolate(d[:, None], size=im.size[::-1], mode='bicubic', align_corners=False)[0, 0].float().cpu().numpy()
        d = ((d - d.min()) / max(d.max() - d.min(), 1e-6) * 255).astype(np.uint8)
        hsv = np.asarray(im.convert('HSV'), np.float32); hue = hsv[..., 0] * 360 / 255; sat, val = hsv[..., 1], hsv[..., 2]
        fg = d >= otsu(d)
        nonplant = (sat < 25) | (((val < 25) | (val > 245)) & (sat < 40))
        m = fg & ~nonplant
        m = ndi.binary_opening(ndi.binary_closing(m, st), st); m = ndi.binary_fill_holes(m)
        lab, n = ndi.label(m)
        if n:
            sizes = ndi.sum(m, lab, range(1, n + 1)); keep = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.02 * m.size)); m = keep
        area = float(m.mean()); green = float(((hue >= 20) & (hue <= 170) & (sat >= 38))[m].mean()) if m.any() else 0.0
        ok = 0.05 <= area <= 0.95 and green >= 0.30
        if ok:
            Image.fromarray((m * 255).astype(np.uint8)).resize((W0, H0), Image.NEAREST).save(OUT / f'{r.md5}.png')
        out.append(dict(img_path=r.img_path, md5=r.md5, source=r.source, label=r.label, ok=ok, area=area, green=green))
        if (k + 1) % 500 == 0 or k + 1 == len(rows):
            pd.DataFrame(out).to_csv(OUT / 'index.csv', index=False)
            print(f'{k + 1}/{len(rows)} | accepted {np.mean([o["ok"] for o in out]):.2%} | {time.time() - t0:.0f}s', flush=True)
    d = pd.DataFrame(out); print(d.groupby('source')[['ok', 'area', 'green']].mean().round(3))


if __name__ == '__main__':
    main()
