"""Leaf masks for field photos with a DSAL-style pipeline (Terzi 2026, "Depth-based segment any leaf", EAAI 180:115242).

Our leaf_mask() in vit_baselines.py only works on lab photos (one plain background), so PlantCity / PlantDoc get no
background swap. This script makes masks for any image, offline, with no training:

  1. Depth Anything V2 (Large) -> relative depth, scaled 0..255 per image (255 = closest)
  2. the depth map rendered twice, as grey and as 'inferno' colours
  3. HQ-SAM (ViT-H) "segment everything" on each rendering: a grid of point prompts, best of 3 masks per point,
     kept if predicted IoU and stability are high, near-duplicates removed
  4. masks whose mean depth < 100 are dropped (background: far leaves, soil, hands)
  5. a mask lying inside another one is merged into it (lesions / leaf parts -> whole leaf)
  6. the mask with the highest Dice against a central box (half the width and height) is kept, if Dice >= 0.2
  7. of the two renderings, the one whose mask has the higher Dice wins

Besides that single central leaf (<md5>.png) it also saves the union of all near masks (<md5>_fg.png), which suits
multi-leaf photos better. Masks are stored at working resolution (long side 512); BgSwapDS resizes them.

Needs transformers (see requirements-masks.txt). Resumable: images already in index.csv are
skipped. Usage (see jobs/16_dsal_masks.pbs):
    python dsal_masks.py masks --sources plantcity,plantdoc
    python dsal_masks.py masks --sources plantvillage --limit 600       # sample, for the check against leaf_mask()
    python dsal_masks.py check                                          # acceptance table, PV agreement, sheets
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = Path(os.environ.get('DSAL_OUT', DATA / 'masks_dsal'))
CHECK = Path(os.environ.get('DSAL_CHECK', ROOT / 'results' / 'dsal_check'))
DEPTH_ID = 'depth-anything/Depth-Anything-V2-Large-hf'
SAM_ID = 'syscv-community/sam-hq-vit-huge'

WORK = 512           # working resolution (long side)
GRID = 16            # 16 x 16 point prompts
PTS_BATCH = 64
PRED_IOU = 0.86      # SAM automatic-mask-generator defaults
STABILITY = float(os.environ.get('DSAL_STAB', 0.92))  # SAM default; the earlier 0.80 was tuned on masks broken by the decoder bug
DEDUP_IOU = 0.7
MIN_AREA = 0.005     # of the image
DEPTH_THR = 100      # paper: masks with mean depth below 100 are background
NEST = 0.9           # A is inside B when 90% of A lies in B
DICE_THR = 0.2       # paper
AREA_OK = (0.05, 0.95)
MODE = os.environ.get('DSAL_MODE', 'v2')   # 'paper' | 'v2' (see DSAL.__call__)
LEAF_HUE = (30, 170)  # degrees: yellow .. green
LEAF_FRAC = 0.5       # v2: share of leaf-coloured pixels a mask needs


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def patch_samhq_decoder():
    """Fix a bug in transformers' SamHQMaskDecoder.forward (seen in 5.21): it unpacks the two-way transformer's output as
    `point_embedding, iou_token_out = ...`, so the updated image embeddings are thrown away and the *input* embeddings
    (B, C, H, W) get `.transpose(2, 3)` -> height and width swapped, masks scrambled. Plain SamMaskDecoder does it right.
    Found 2026-10-28; every HQ-SAM mask made before this fix (smoke tests 'paper' and 'v2') is invalid."""
    import inspect, textwrap
    from transformers.models.sam_hq import modeling_sam_hq as msh
    cls = msh.SamHQMaskDecoder
    if getattr(cls, '_dsal_patched', False):
        return
    src = textwrap.dedent(inspect.getsource(cls.forward))
    bad = 'point_embedding, iou_token_out = self.transformer('
    if bad not in src:
        log('SamHQ decoder: bug not present in this transformers version, no patch needed')
        return
    src = src.replace(bad, 'point_embedding, image_embeddings = self.transformer(')
    ns = {}
    exec(compile(src, inspect.getsourcefile(cls), 'exec'), msh.__dict__, ns)
    cls.forward = ns['forward']
    cls._dsal_patched = True
    log('SamHQ decoder patched (keep transformer image embeddings)')


class DSAL:
    def __init__(self, device):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation, SamHQModel, SamHQProcessor
        self.torch, self.dev = torch, device
        patch_samhq_decoder()
        self.dproc = AutoImageProcessor.from_pretrained(DEPTH_ID)
        self.dmodel = AutoModelForDepthEstimation.from_pretrained(DEPTH_ID).to(device).eval()
        self.sproc = SamHQProcessor.from_pretrained(SAM_ID)
        self.smodel = SamHQModel.from_pretrained(SAM_ID).to(device).eval()
        import matplotlib
        self.inferno = (matplotlib.colormaps['inferno'](np.arange(256))[:, :3] * 255).astype(np.uint8)

    def depth(self, im):
        """Relative depth 0..255 (255 = closest), at the image's size."""
        torch = self.torch
        with torch.no_grad():
            x = self.dproc(images=im, return_tensors='pt').to(self.dev)
            d = self.dmodel(**x).predicted_depth                       # inverse depth: larger = closer
            d = torch.nn.functional.interpolate(d[:, None], size=im.size[::-1], mode='bicubic', align_corners=False)
        d = d[0, 0].float().cpu().numpy()
        d = (d - d.min()) / max(d.max() - d.min(), 1e-6)
        return (d * 255).astype(np.uint8)

    def segment_all(self, rgb):
        """SAM 'everything' masks of an HxWx3 uint8 image -> list of (bool mask HxW, score)."""
        torch = self.torch
        from PIL import Image
        im = Image.fromarray(rgb)
        H, W = rgb.shape[:2]
        x = self.sproc(images=im, return_tensors='pt').to(self.dev)
        with torch.no_grad():
            emb, inter = self.smodel.get_image_embeddings(x['pixel_values'])
        g = (np.arange(GRID) + 0.5) / GRID
        pts = [[float(a * W), float(b * H)] for b in g for a in g]
        out = []
        for i in range(0, len(pts), PTS_BATCH):
            chunk = pts[i:i + PTS_BATCH]
            p = self.sproc(images=im, input_points=[[[q] for q in chunk]], input_labels=[[[1] for _ in chunk]],
                           return_tensors='pt').to(self.dev)
            with torch.no_grad():
                o = self.smodel(image_embeddings=emb, intermediate_embeddings=inter, input_points=p['input_points'],
                                input_labels=p['input_labels'], multimask_output=True)
            logits = self.sproc.post_process_masks(o.pred_masks.float().cpu(), p['original_sizes'].cpu(),
                                                   p['reshaped_input_sizes'].cpu(), binarize=False)[0]  # (P, 3, H, W)
            iou = o.iou_scores[0].float().cpu()                                                         # (P, 3)
            best = iou.argmax(1)
            for j in range(len(chunk)):
                lg, s = logits[j, best[j]], float(iou[j, best[j]])
                if s < PRED_IOU:
                    continue
                hi, lo = (lg > 1).sum().item(), (lg > -1).sum().item()
                if lo == 0 or hi / lo < STABILITY:
                    continue
                m = (lg > 0).numpy()
                if m.mean() >= MIN_AREA:
                    out.append((m, s))
        out.sort(key=lambda t: -t[1])                                  # greedy de-duplication
        kept = []
        for m, s in out:
            if all((m & k).sum() / max((m | k).sum(), 1) < DEDUP_IOU for k, _ in kept):
                kept.append((m, s))
        return kept

    def __call__(self, im):
        """-> dict(mask, fg, stats) for a PIL image; mask/fg are bool arrays at working resolution, or None.
        MODE 'paper': SAM on the two depth renderings only, near = mean depth >= 100 (Terzi 2026).
        MODE 'v2'   : SAM also on the RGB photo; near = mean depth >= the image's median depth; a mask must be at least
                      LEAF_FRAC leaf-coloured (yellow..green hue, not grey/white). Depth renderings alone give one smooth
                      'near blob' per field photo, not separate leaves (smoke test 2026-10-27)."""
        from PIL import Image
        s = WORK / max(im.size)
        if s < 1:
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BILINEAR)
        d = self.depth(im)
        H, W = d.shape
        box = np.zeros((H, W), bool)
        box[H // 4: H - H // 4, W // 4: W - W // 4] = True
        renders = [('gray', np.repeat(d[..., None], 3, 2)), ('inferno', self.inferno[d])]
        if MODE == 'v2':
            renders.insert(0, ('rgb', np.asarray(im)))
            hsv = np.asarray(im.convert('HSV'), np.float32)
            hue = hsv[..., 0] * 360 / 255
            leafy = (hue >= LEAF_HUE[0]) & (hue <= LEAF_HUE[1]) & (hsv[..., 1] >= 38) & (hsv[..., 2] >= 30)
            depth_thr = float(np.median(d))
        else:
            depth_thr = DEPTH_THR
        cands = []                                                     # (mask, score, rendering) from all renderings
        for name, rgb in renders:
            cands += [(m, sc, name) for m, sc in self.segment_all(rgb)]
        cands.sort(key=lambda t: -t[1])                                # de-duplicate across renderings
        uniq = []
        for m, sc, name in cands:
            if all((m & k).sum() / max((m | k).sum(), 1) < DEDUP_IOU for k, _ in uniq):
                uniq.append((m, name))
        near = [(m, n) for m, n in uniq if d[m].mean() >= depth_thr
                and (MODE != 'v2' or leafy[m].mean() >= LEAF_FRAC)]
        near.sort(key=lambda t: -t[0].sum())                           # merge masks nested in a larger one
        merged = []
        for m, n in near:
            for k in range(len(merged)):
                if (m & merged[k][0]).sum() >= NEST * m.sum():
                    merged[k] = (merged[k][0] | m, merged[k][1])
                    break
            else:
                merged.append((m, n))
        fg = np.any([m for m, _ in merged], 0) if merged else None
        best = None
        for m, n in merged:
            dice = 2 * (m & box).sum() / (m.sum() + box.sum())
            if dice >= DICE_THR and (best is None or dice > best['dice']):
                best = dict(mask=m, fg=fg, dice=float(dice), cmap=n, n_cand=len(uniq), n_near=len(merged))
        if best is None:
            return dict(mask=None, fg=None, stats=dict(dice=0.0, cmap='', n_cand=len(uniq), n_near=len(merged), area=0.0,
                                                      fg_area=0.0, depth_in=np.nan, depth_out=np.nan, green_in=np.nan,
                                                      green_out=np.nan))
        m = best['mask']
        a = np.asarray(im, np.float32)
        exg = 2 * a[..., 1] - a[..., 0] - a[..., 2]                    # excess green: leaf vs. background sanity check
        st = dict(dice=best['dice'], cmap=best['cmap'], n_cand=best['n_cand'], n_near=best['n_near'],
                  area=float(m.mean()), fg_area=float(best['fg'].mean()),
                  depth_in=float(d[m].mean()), depth_out=float(d[~m].mean()) if (~m).any() else np.nan,
                  green_in=float(exg[m].mean()), green_out=float(exg[~m].mean()) if (~m).any() else np.nan)
        return dict(mask=m, fg=best['fg'], stats=st)


def cmd_masks(a):
    import torch
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    man = pd.read_csv(DATA / 'manifest_master.csv', usecols=['img_path', 'md5', 'source', 'label'])
    man = man[man.source.isin(a.sources.split(','))].drop_duplicates('md5')
    if a.limit:
        man = pd.concat([g.sample(min(len(g), a.limit), random_state=0) for _, g in man.groupby('source')])
    OUT.mkdir(exist_ok=True)
    idx_path = OUT / 'index.csv'
    done = set(pd.read_csv(idx_path, dtype={'md5': str}).md5) if idx_path.exists() else set()
    todo = man[~man.md5.isin(done)]
    log(f'{len(todo):,} images to do ({len(man) - len(todo):,} already done) on {a.device}')
    if not len(todo):
        return
    model = DSAL(a.device if a.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
    rows, t0 = [], time.time()

    def flush():
        if rows:
            pd.DataFrame(rows).to_csv(idx_path, mode='a', header=not idx_path.exists(), index=False)
            rows.clear()

    for n, r in enumerate(todo.itertuples(), 1):
        try:
            res = model(Image.open(DATA / r.img_path).convert('RGB'))
        except Exception as e:                                         # one broken image must not stop the job
            log(f'FAILED {r.img_path}: {type(e).__name__}: {e}')
            continue
        st = res['stats']
        ok = res['mask'] is not None and AREA_OK[0] <= st['area'] <= AREA_OK[1]
        if res['mask'] is not None:
            Image.fromarray(res['mask'].astype(np.uint8) * 255).save(OUT / f'{r.md5}.png')
            Image.fromarray(res['fg'].astype(np.uint8) * 255).save(OUT / f'{r.md5}_fg.png')
        rows.append(dict(img_path=r.img_path, md5=r.md5, source=r.source, label=r.label, ok=ok, mode=MODE, **st))
        if n % 50 == 0 or n == len(todo):
            flush()
            el = time.time() - t0
            log(f'{n:,}/{len(todo):,}  {el / n:.2f}s/img  eta {(len(todo) - n) * el / n / 3600:.1f}h')
        if a.hours and time.time() - t0 > a.hours * 3600:
            flush(); log('time budget used up: resubmit to continue'); sys.exit(3)
    flush()


def overlay(img_path, mpath, size=192):
    from PIL import Image
    im = Image.open(DATA / img_path).convert('RGB')
    im.thumbnail((size, size))
    a = np.asarray(im, np.float32)
    if mpath and Path(mpath).exists():
        m = np.asarray(Image.open(mpath).convert('L').resize(im.size, Image.NEAREST)) > 127
        a[~m] = a[~m] * 0.25 + np.array([255, 0, 255]) * 0.35         # background tinted magenta
    else:
        a = a * 0.4
    t = np.full((size, size, 3), 255, np.uint8)
    t[:a.shape[0], :a.shape[1]] = a.clip(0, 255).astype(np.uint8)
    return t


def sheet(rows, path, col='mask', cols=8):
    from PIL import Image
    tiles = []
    for r in rows.itertuples():
        mp = OUT / (f'{r.md5}.png' if col == 'mask' else f'{r.md5}_fg.png')
        tiles.append(overlay(r.img_path, mp))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    Image.fromarray(grid).save(path, quality=85)


def cmd_check(a):
    from PIL import Image
    idx = pd.read_csv(OUT / 'index.csv', dtype={'md5': str}).drop_duplicates('md5', keep='last')
    CHECK.mkdir(parents=True, exist_ok=True)
    lines = ['# DSAL mask check', '', f'{len(idx):,} images processed.', '',
             '## Accepted masks per source (mask found, 5-95% of the image)', '']
    t = idx.groupby('source').agg(n=('ok', 'size'), accepted=('ok', 'mean'), area=('area', 'median'),
                                  fg_area=('fg_area', 'median'), dice=('dice', 'median'),
                                  greener_inside=('green_in', lambda s: np.nan))
    t['greener_inside'] = idx.assign(g=idx.green_in > idx.green_out).groupby('source').g.mean()
    t['accepted'] = (t.accepted * 100).round(1)
    t['greener_inside'] = (t.greener_inside * 100).round(1)
    lines += [t.round(3).to_markdown(), '',
              '`greener_inside` = % of images whose mask is greener (excess-green) than the rest: a rough sign that '
              'the mask is on a leaf.', '']
    per = idx.groupby(['source', 'label']).ok.mean().unstack(0).mul(100).round(0)
    lines += ['## Accepted % per class', '', per.to_markdown(), '']
    pv = idx[idx.source == 'plantvillage']
    if len(pv):                                                       # agreement with the lab-photo heuristic
        heur = pd.read_csv(DATA / 'masks' / 'index.csv', dtype={'md5': str})
        heur = set(heur[heur.ok.astype(bool)].md5)
        ious = []
        for r in pv[pv.ok & pv.md5.isin(heur)].itertuples():
            h = np.asarray(Image.open(DATA / 'masks' / f'{r.md5}.png').convert('L')) > 127
            for name in ('', '_fg'):
                d = Image.open(OUT / f'{r.md5}{name}.png').convert('L').resize(h.shape[::-1], Image.NEAREST)
                d = np.asarray(d) > 127
                ious.append(dict(md5=r.md5, kind=name or 'center', iou=(h & d).sum() / max((h | d).sum(), 1)))
        if ious:
            iu = pd.DataFrame(ious).groupby('kind').iou.describe(percentiles=[.1, .5])
            lines += ['## PlantVillage: IoU with the lab heuristic leaf_mask() (reference)', '', iu.round(3).to_markdown(), '']
    for src, g in idx.groupby('source'):
        smp = g.sample(min(len(g), 48), random_state=1)
        sheet(smp, CHECK / f'sheet_{src}_center.jpg', 'mask')
        sheet(smp, CHECK / f'sheet_{src}_fg.jpg', 'fg')
        lines.append(f'- sheets: `results/dsal_check/sheet_{src}_center.jpg`, `sheet_{src}_fg.jpg` '
                     '(background tinted magenta, darkened = no mask)')
    (CHECK / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('masks')
    m.add_argument('--sources', default='plantcity,plantdoc')
    m.add_argument('--limit', type=int, default=0, help='random images per source (0 = all)')
    m.add_argument('--device', default='auto')
    m.add_argument('--hours', type=float, default=0)
    sub.add_parser('check')
    a = p.parse_args()
    {'masks': cmd_masks, 'check': cmd_check}[a.cmd](a)
