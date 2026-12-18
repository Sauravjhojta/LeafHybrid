"""Leaf masks v3: DSAL candidates + OWLv2 'leaf' detector + a small classifier trained on the hand labels.

Why: the hand-label check (results/mask_gt/report.md, 2026-10-30) showed DSAL masks fail on field photos in five ways:
a leaf merged into a bigger background mask (leaf on cloth -> cloth), dense canopy -> one blob, wrong object (fruit,
blurry background leaf, inset figure), the all-near-leaves union taking stems / hands / blurry leaves, and the centre
mask finding only one of several leaves. The hand labels define the target: all sharp, in-focus leaves, nothing else.

Pipeline per image (long side 512, like DSAL):
  1. candidates = HQ-SAM 'everything' masks on the photo + the two depth renderings (DSAL v2), plus HQ-SAM masks
     prompted with every OWLv2 'leaf' box; near-duplicates removed. No depth / nesting rule here.
  2. per-candidate features: size, border contact, depth vs image, leaf colour, sharpness, overlap with OWLv2 boxes for
     leaf / fruit / hand / stem / text, how many candidates it contains (blob), SAM score, ...
  3. a gradient-boosting classifier says "is this candidate (almost) all leaf?" (target: >= 85% of its pixels inside
     the hand-drawn mask); the mask = union of candidates with p >= THR, small holes filled.
  4. image gate: no mask when the union is tiny or its mean p is low (a missing mask is better than a wrong one).

Usage (segenv; GPU steps through jobs/20_mask_v3.pbs):
    python mask_v3.py cache                       # GPU: candidates for the 259 labelled images -> results/mask_v3/cache/
    python mask_v3.py tune                        # CPU: features, grouped 5-fold CV, thresholds, report, final model
    python mask_v3.py apply --sources plantcity,plantdoc   # GPU: masks for all photos -> data/masks_v3/
"""
import argparse, json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'mask_gt'))
import dsal_masks as D                                                  # noqa: E402

DATA = ROOT / 'data'
RES = ROOT / 'results' / 'mask_v3'
CACHE = RES / 'cache'
OUT = Path(os.environ.get('V3_OUT', DATA / 'masks_v3'))
OWL_ID = 'google/owlv2-base-patch16-ensemble'
QUERIES = ['a photo of a leaf', 'a photo of a fruit', 'a photo of a human hand', 'a photo of a plant stem',
           'a photo of text']
QNAMES = ['leaf', 'fruit', 'hand', 'stem', 'text']
OWL_THR = 0.05
LEAF_BOX_THR = 0.10        # boxes used as SAM prompts
MAX_BOXES = 40
GOOD_PREC = 0.85           # candidate label: >= 85% of its pixels are hand-labelled leaf
log = D.log


# ------------------------------------------------------------------------------------------------ GPU: candidates
class Extractor(D.DSAL):
    def __init__(self, device):
        super().__init__(device)
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.oproc = Owlv2Processor.from_pretrained(OWL_ID)
        self.omodel = Owlv2ForObjectDetection.from_pretrained(OWL_ID).to(device).eval()

    def owl(self, im):
        torch = self.torch
        x = self.oproc(text=[QUERIES], images=im, return_tensors='pt').to(self.dev)
        with torch.no_grad():
            o = self.omodel(**x)
        s = max(im.size)                                                # OWLv2 pads to a square
        r = self.oproc.post_process_grounded_object_detection(o, threshold=OWL_THR, target_sizes=[(s, s)])[0]
        b = r['boxes'].float().cpu().numpy()
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, im.size[0]); b[:, [1, 3]] = b[:, [1, 3]].clip(0, im.size[1])
        return b, r['scores'].float().cpu().numpy(), r['labels'].cpu().numpy()

    def box_masks(self, im, boxes):
        torch = self.torch
        if not len(boxes):
            return []
        x = self.sproc(images=im, return_tensors='pt').to(self.dev)
        with torch.no_grad():
            emb, inter = self.smodel.get_image_embeddings(x['pixel_values'])
        out = []
        for i in range(0, len(boxes), 16):
            chunk = [list(map(float, b)) for b in boxes[i:i + 16]]
            p = self.sproc(images=im, input_boxes=[chunk], return_tensors='pt').to(self.dev)
            with torch.no_grad():
                o = self.smodel(image_embeddings=emb, intermediate_embeddings=inter, input_boxes=p['input_boxes'],
                                multimask_output=False)
            lg = self.sproc.post_process_masks(o.pred_masks.float().cpu(), p['original_sizes'].cpu(),
                                               p['reshaped_input_sizes'].cpu(), binarize=False)[0]   # (nb, 1, H, W)
            iou = o.iou_scores[0].float().cpu()
            for j in range(len(chunk)):
                m = (lg[j, 0] > 0).numpy()
                if m.mean() >= D.MIN_AREA:
                    out.append((m, float(iou[j, 0])))
        return out

    def __call__(self, im):
        from PIL import Image
        s = D.WORK / max(im.size)
        if s < 1:
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BILINEAR)
        d = self.depth(im)
        boxes, scores, labels = self.owl(im)
        leaf = boxes[(labels == 0) & (scores >= LEAF_BOX_THR)]
        leaf = leaf[np.argsort(-scores[(labels == 0) & (scores >= LEAF_BOX_THR)])][:MAX_BOXES]
        cands = [(m, sc, 'box') for m, sc in self.box_masks(im, leaf)]
        for name, rgb in [('rgb', np.asarray(im)), ('gray', np.repeat(d[..., None], 3, 2)), ('inferno', self.inferno[d])]:
            cands += [(m, sc, name) for m, sc in self.segment_all(rgb)]
        cands.sort(key=lambda t: -t[1])
        uniq = []
        for m, sc, n in cands:
            if all((m & k).sum() / max((m | k).sum(), 1) < D.DEDUP_IOU for k, _, _ in uniq):
                uniq.append((m, sc, n))
        return dict(rgb=np.asarray(im), depth=d, masks=[u[0] for u in uniq], sam=np.array([u[1] for u in uniq]),
                    src=[u[2] for u in uniq], owl_boxes=boxes, owl_scores=scores, owl_labels=labels)


def save_cache(path, ex):
    H, W = ex['depth'].shape
    packed = np.packbits(np.stack(ex['masks']).reshape(len(ex['masks']), -1), axis=1) if ex['masks'] else np.zeros((0, 0), np.uint8)
    np.savez_compressed(path, shape=np.array([H, W]), masks=packed, sam=ex['sam'], src=np.array(ex['src']),
                        depth=ex['depth'], owl_boxes=ex['owl_boxes'], owl_scores=ex['owl_scores'], owl_labels=ex['owl_labels'])


def load_cache(path, rgb):
    z = np.load(path)
    H, W = z['shape']
    n = len(z['sam'])
    masks = list(np.unpackbits(z['masks'], axis=1)[:, :H * W].reshape(n, H, W).astype(bool)) if n else []
    return dict(rgb=rgb, depth=z['depth'], masks=masks, sam=z['sam'], src=list(z['src']),
                owl_boxes=z['owl_boxes'], owl_scores=z['owl_scores'], owl_labels=z['owl_labels'])


def work_rgb(img_path):
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    im = Image.open(img_path).convert('RGB')
    s = D.WORK / max(im.size)
    if s < 1:
        im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BILINEAR)
    return im


# ------------------------------------------------------------------------------------------------ features
def features(ex):
    """-> DataFrame, one row per candidate."""
    from scipy import ndimage as ndi
    rgb, d, masks = ex['rgb'].astype(np.float32), ex['depth'].astype(np.float32), ex['masks']
    H, W = d.shape
    n = len(masks)
    if not n:
        return pd.DataFrame()
    hsv = np.asarray(__import__('PIL.Image', fromlist=['Image']).fromarray(ex['rgb']).convert('HSV'), np.float32)
    hue = hsv[..., 0] * 360 / 255
    leafy = (hue >= D.LEAF_HUE[0]) & (hue <= D.LEAF_HUE[1]) & (hsv[..., 1] >= 38) & (hsv[..., 2] >= 30)
    exg = 2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]
    gray = rgb.mean(2)
    sharp = ndi.uniform_filter(np.abs(ndi.laplace(ndi.gaussian_filter(gray, 0.7))), 9)
    sharp_med = float(np.median(sharp)) + 1e-3
    d_med = float(np.median(d))
    yy, xx = np.mgrid[0:H, 0:W]
    cy, cx = (yy - H / 2) / (H / 2), (xx - W / 2) / (W / 2)
    rad = np.sqrt(cy ** 2 + cx ** 2)
    boxes, scores, labels = ex['owl_boxes'], ex['owl_scores'], ex['owl_labels']
    areas = np.array([m.sum() for m in masks], np.float64)
    flat = np.stack(masks).reshape(n, -1).astype(np.float32)
    inter = flat @ flat.T                                               # pairwise overlaps
    rows = []
    for i, m in enumerate(masks):
        a = areas[i]
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        ring = ndi.binary_dilation(m, iterations=6) & ~m
        er = ndi.binary_erosion(m, iterations=2)
        er = er if er.any() else m
        f = dict(area=a / (H * W), bbox_fill=a / ((y1 - y0) * (x1 - x0)),
                 borders=int(m[0].any()) + int(m[-1].any()) + int(m[:, 0].any()) + int(m[:, -1].any()),
                 border_frac=(m[0].sum() + m[-1].sum() + m[:, 0].sum() + m[:, -1].sum()) / (2 * (H + W)),
                 centre_dist=float(rad[m].mean()), sam=float(ex['sam'][i]),
                 src_box=ex['src'][i] == 'box', src_rgb=ex['src'][i] == 'rgb', src_depth=ex['src'][i] in ('gray', 'inferno'),
                 depth_rel=(d[m].mean() - d_med) / 255, depth_ring=(d[m].mean() - d[ring].mean()) / 255 if ring.any() else 0,
                 depth_std=d[m].std() / 255,
                 leafy=leafy[m].mean(), leafy_ring=leafy[ring].mean() if ring.any() else 0,
                 exg=exg[m].mean() / 255, exg_ring=(exg[m].mean() - exg[ring].mean()) / 255 if ring.any() else 0,
                 sat=hsv[..., 1][m].mean() / 255, val=hsv[..., 2][m].mean() / 255,
                 sharp_rel=float(np.median(sharp[er])) / sharp_med,
                 edge=float(sharp[ring].mean() / sharp_med) if ring.any() else 0,
                 n_inside=int(((inter[i] >= 0.9 * areas) & (np.arange(n) != i)).sum()),        # candidates it contains
                 n_outside=int(((inter[i] >= 0.9 * a) & (areas > a)).sum()),                  # candidates containing it
                 n_cand=n, rank_area=float((areas > a).mean()))
        # OWLv2: best match per query; match = score * (share of mask in box) * (share of box covered by mask)
        for q, qn in enumerate(QNAMES):
            best, best_in = 0.0, 0.0
            for b, sc in zip(boxes[labels == q], scores[labels == q]):
                bx0, by0, bx1, by1 = [int(round(v)) for v in b]
                if bx1 <= bx0 or by1 <= by0:
                    continue
                inbox = m[by0:by1, bx0:bx1].sum()
                cov_m, cov_b = inbox / a, inbox / ((by1 - by0) * (bx1 - bx0))
                best = max(best, sc * cov_m * cov_b)
                best_in = max(best_in, sc * cov_m)
            f[f'owl_{qn}'], f[f'owl_{qn}_in'] = best, best_in
        f['n_leaf_boxes'] = int(((labels == 0) & (scores >= LEAF_BOX_THR)).sum())
        rows.append(f)
    return pd.DataFrame(rows).astype(float)


def assemble(masks, p, thr, hole=0.01):
    """Union of candidates with p >= thr, holes smaller than `hole` of the image filled."""
    from scipy import ndimage as ndi
    sel = [m for m, q in zip(masks, p) if q >= thr]
    if not sel:
        return None, 0.0
    u = np.any(sel, 0)
    filled = ndi.binary_fill_holes(u)
    holes, k = ndi.label(filled & ~u)
    if k:
        sizes = ndi.sum(np.ones_like(u), holes, range(1, k + 1))
        small = np.isin(holes, 1 + np.nonzero(sizes < hole * u.size)[0])
        u = u | small
    w = np.array([m.sum() for m, q in zip(masks, p) if q >= thr], float)
    return u, float((np.array([q for q in p if q >= thr]) * w).sum() / w.sum())


def gate_ok(mask, conf, g):
    return mask is not None and mask.mean() >= g['min_area'] and conf >= g['min_conf']


# ------------------------------------------------------------------------------------------------ commands
def labelled():
    L = json.load(open(ROOT / 'mask_gt' / 'labels.json'))
    man = pd.read_csv(DATA / 'manifest_master.csv', usecols=['img_path', 'md5']).drop_duplicates('md5').set_index('md5')
    return L, man


def cmd_cache(a):
    import torch
    L, man = labelled()
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [m for m in L if not (CACHE / f'{m}.npz').exists()][:a.limit or None]
    log(f'{len(todo)} labelled images to cache')
    if not todo:
        return
    ex = Extractor('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    for n, md5 in enumerate(todo, 1):
        save_cache(CACHE / f'{md5}.npz', ex(work_rgb(DATA / man.loc[md5, 'img_path'])))
        if n % 20 == 0 or n == len(todo):
            log(f'{n}/{len(todo)}  {(time.time() - t0) / n:.2f}s/img')


def cmd_tune(a):
    from score_masks import gt_mask, pred_mask, METHODS
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    L, man = labelled()
    feats, gts, exs = [], {}, {}
    for md5, r in L.items():
        if r.get('none') or r.get('unsure') or not (CACHE / f'{md5}.npz').exists():
            continue
        ex = load_cache(CACHE / f'{md5}.npz', np.asarray(work_rgb(DATA / man.loc[md5, 'img_path'])))
        H, W = ex['depth'].shape
        g = gt_mask(dict(r, w=W, h=H))
        gts[md5], exs[md5] = g, ex
        f = features(ex)
        if not len(f):
            continue
        f['md5'], f['source'] = md5, r['source']
        f['prec'] = [(m & g).sum() / m.sum() for m in ex['masks']]
        feats.append(f)
    F = pd.concat(feats, ignore_index=True)
    F['y'] = (F.prec >= GOOD_PREC).astype(int)
    cols = [c for c in F.columns if c not in ('md5', 'source', 'prec', 'y')]
    log(f'{len(gts)} images, {len(F)} candidates, {F.y.mean():.1%} good')
    clf = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                 l2_regularization=1.0, random_state=0)
    # out-of-fold p for every candidate (folds by image, so no image is scored by a model that saw it)
    imgs = np.array(sorted(gts))
    rng = np.random.RandomState(0); rng.shuffle(imgs)
    fold = {m: i % 5 for i, m in enumerate(imgs)}
    F['fold'] = F.md5.map(fold)
    F['p'] = 0.0
    for k in range(5):
        tr, te = F.fold != k, F.fold == k
        F.loc[te, 'p'] = clf().fit(F.loc[tr, cols], F.loc[tr, 'y']).predict_proba(F.loc[te, cols])[:, 1]
    # thresholds chosen on folds 0-2 (dev), reported on folds 3-4 (test)
    def evaluate(md5s, thr, g):
        rows = []
        for m in md5s:
            sub = F[F.md5 == m]
            mask, conf = assemble([exs[m]['masks'][i] for i in range(len(sub))], sub.p.values, thr) if len(sub) else (None, 0)
            ok = gate_ok(mask, conf, g)
            gt = gts[m]
            iou = ((mask & gt).sum() / max((mask | gt).sum(), 1)) if ok else np.nan
            prec = ((mask & gt).sum() / max(mask.sum(), 1)) if ok else np.nan
            rows.append(dict(md5=m, source=L[m]['source'], label=L[m]['label'], iou=iou, prec=prec))
        return pd.DataFrame(rows)
    dev = [m for m in gts if fold[m] < 3]
    test = [m for m in gts if fold[m] >= 3]
    best, grid = None, []
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        for mc in (0.0, 0.5, 0.6, 0.7):
            g = dict(min_area=0.02, min_conf=mc)
            e = evaluate(dev, thr, g)
            c = e.iou.notna()
            cov, iou, wrong = c.mean(), e.iou[c].mean(), (e.iou[c] < 0.5).mean()
            # objective: mean IoU over ALL images, a missing mask counting 0.3 (better than wrong, worse than good)
            obj = e.iou.fillna(0.3).clip(lower=0).mean() - 0.5 * (e.iou < 0.5).mean()
            grid.append(dict(thr=thr, min_conf=mc, coverage=cov, iou=iou, wrong=wrong, obj=obj))
            if best is None or obj > best[0]:
                best = (obj, thr, g)
    _, thr, g = best
    log(f'chosen on dev: thr {thr}, gate {g}')
    te = evaluate(test, thr, g)
    # the old masks on the same test images, same resolution
    old = []
    for m in test:
        H, W = gts[m].shape
        for meth in ('dsal', 'dsal_fg', 'lab'):
            p = pred_mask(METHODS[meth](m), (W, H))
            old.append(dict(md5=m, source=L[m]['source'], method=meth,
                            iou=((p & gts[m]).sum() / max((p | gts[m]).sum(), 1)) if p is not None else np.nan,
                            prec=((p & gts[m]).sum() / max(p.sum(), 1)) if p is not None else np.nan))
    allm = pd.concat([pd.DataFrame(old), te.assign(method='v3')])

    def summ(df):
        r = []
        for (meth, src), x in df.groupby(['method', 'source']):
            c = x.iou.notna()
            r.append(dict(method=meth, source=src, n=len(x), coverage=100 * c.mean(), iou_mean=x.iou[c].mean(),
                          iou_median=x.iou[c].median(), precision=x.prec[c].mean(), good=100 * (x.iou[c] >= 0.8).mean(),
                          wrong=100 * (x.iou[c] < 0.5).mean()))
        return pd.DataFrame(r).round(3)
    RES.mkdir(parents=True, exist_ok=True)
    S = summ(allm)
    imp = pd.DataFrame({'feature': cols})
    final = clf().fit(F[cols], F.y)
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(final, F[cols], F.y, n_repeats=3, random_state=0, scoring='roc_auc')
    imp['importance'] = pi.importances_mean
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(F.y, F.p)
    pickle.dump(dict(model=final, cols=cols, thr=thr, gate=g), open(RES / 'model.pkl', 'wb'))
    te.to_csv(RES / 'test_per_image.csv', index=False)
    F.drop(columns=['prec']).to_csv(RES / 'candidates.csv', index=False)
    per_cls = []
    for (src, lab), x in te.groupby(['source', 'label']):
        c = x.iou.notna()
        per_cls.append(dict(source=src, label=lab, n=len(x), coverage=100 * c.mean(), iou_mean=x.iou[c].mean(),
                            wrong=100 * (x.iou[c] < 0.5).mean()))
    rep = ['# Leaf masks v3 vs hand labels\n',
           f'{len(gts)} labelled images, {len(F):,} candidates ({F.y.mean():.1%} good = >= {GOOD_PREC:.0%} inside the hand mask). '
           f'Candidate classifier out-of-fold ROC-AUC {auc:.3f} (5 folds by image).\n',
           f'Threshold and gate chosen on {len(dev)} dev images: p >= {thr}, gate {g}. Scores below are on the other '
           f'{len(test)} test images only; old masks scored on the same images and resolution.\n',
           'coverage = % of images given a mask; IoU/precision over covered images; good = IoU >= 0.8; wrong = IoU < 0.5.\n',
           '## Test images\n', S.to_markdown(index=False),
           '\n## v3 per class (test)\n', pd.DataFrame(per_cls).round(3).to_markdown(index=False),
           '\n## Threshold grid (dev)\n', pd.DataFrame(grid).round(3).to_markdown(index=False),
           '\n## Feature importance (permutation, ROC-AUC drop)\n',
           imp.sort_values('importance', ascending=False).round(4).to_markdown(index=False)]
    (RES / 'report.md').write_text('\n'.join(rep) + '\n')
    log(f'report: {RES / "report.md"}')
    print(S.to_string(index=False))


def cmd_apply(a):
    import torch
    from PIL import Image
    M = pickle.load(open(RES / 'model.pkl', 'rb'))
    man = pd.read_csv(DATA / 'manifest_master.csv', usecols=['img_path', 'md5', 'source', 'label'])
    man = man[man.source.isin(a.sources.split(','))].drop_duplicates('md5')
    if a.limit:
        man = pd.concat([g.sample(min(len(g), a.limit), random_state=0) for _, g in man.groupby('source')])
    OUT.mkdir(parents=True, exist_ok=True)
    idx_path = OUT / 'index.csv'
    done = set(pd.read_csv(idx_path, dtype={'md5': str}).md5) if idx_path.exists() else set()
    todo = man[~man.md5.isin(done)]
    log(f'{len(todo):,} images to do ({len(man) - len(todo):,} done)')
    if not len(todo):
        return
    ex = Extractor('cuda' if torch.cuda.is_available() else 'cpu')
    rows, t0 = [], time.time()

    def flush():
        if rows:
            pd.DataFrame(rows).to_csv(idx_path, mode='a', header=not idx_path.exists(), index=False); rows.clear()
    for n, r in enumerate(todo.itertuples(), 1):
        try:
            e = ex(work_rgb(DATA / r.img_path))
            f = features(e)
            p = M['model'].predict_proba(f[M['cols']])[:, 1] if len(f) else np.array([])
            mask, conf = assemble(e['masks'], p, M['thr'])
        except Exception as err:
            log(f'FAILED {r.img_path}: {type(err).__name__}: {err}'); continue
        ok = gate_ok(mask, conf, M['gate'])
        if mask is not None:
            Image.fromarray(mask.astype(np.uint8) * 255).save(OUT / f'{r.md5}.png')
        rows.append(dict(img_path=r.img_path, md5=r.md5, source=r.source, label=r.label, ok=ok,
                         area=float(mask.mean()) if mask is not None else 0.0, conf=conf, n_cand=len(p),
                         n_sel=int((p >= M['thr']).sum())))
        if n % 50 == 0 or n == len(todo):
            flush(); el = time.time() - t0
            log(f'{n:,}/{len(todo):,}  {el / n:.2f}s/img  eta {(len(todo) - n) * el / n / 3600:.1f}h')
        if a.hours and time.time() - t0 > a.hours * 3600:
            flush(); log('time budget used up: resubmit to continue'); sys.exit(3)
    flush()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['cache', 'tune', 'apply'])
    ap.add_argument('--sources', default='plantcity,plantdoc')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--hours', type=float, default=0)
    a = ap.parse_args()
    {'cache': cmd_cache, 'tune': cmd_tune, 'apply': cmd_apply}[a.cmd](a)
