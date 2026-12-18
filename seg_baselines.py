"""Segmentation baselines for the field leaf masks: U-Net and DeepLabV3+ trained on the same hand labels as the
mask_v3 selector, evaluated on the same held-out photographs with the same metrics.

Protocol (identical to mask_v3 tune): the labelled photographs with a cache entry are shuffled with RandomState(0) and
split into 5 folds by photograph; folds 3 and 4 are the test photographs (102). For each test fold k the networks are
trained on the other four folds (as the selector's out-of-fold probabilities are) and predict fold k. Fixed recipe, no
tuning on test photographs: input = photograph with long side 512 resized to 384 x 384, random scale crop + flips +
colour jitter, BCE + Dice loss, AdamW (lr 3e-4, wd 1e-4, cosine), 60 epochs, batch 8, AMP; prediction thresholded at 0.5,
upsampled to the label size. Seeds 0, 1, 2.

Run in segenv (GPU):  python seg_baselines.py train      -> results/mask_v3/seg_baselines/{per_image.csv, preds/*.png}
                       python seg_baselines.py report     -> results/mask_v3/seg_baselines/summary.csv (CPU)
                       python seg_baselines.py apply      -> data/masks_unet/, data/masks_dlv3/ (field masks for the classifier)
apply: each network is trained once on all 256 labelled photographs (seed 0, same recipe) and predicts every PlantCity and
PlantDoc photograph. The same image gate as mask_v3 is used (mask >= 2% of the image and confidence >= 0.7, confidence =
mean probability inside the predicted mask), so both mask sources are filtered alike; index.csv has the mask_v3 format."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'mask_gt'))
OUTD = ROOT / 'results' / 'mask_v3' / 'seg_baselines'
CACHE = ROOT / 'results' / 'mask_v3' / 'cache'
SIZE, EPOCHS, BATCH = 384, 60, 8
MODELS = {'U-Net (ResNet-34)': ('Unet', 'resnet34'), 'DeepLabV3+ (ResNet-50)': ('DeepLabV3Plus', 'resnet50')}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def dataset():
    """Same image set, ground truth and folds as mask_v3.cmd_tune."""
    import mask_v3 as M
    from score_masks import gt_mask
    L, man = M.labelled()
    data = {}
    for md5, r in L.items():
        if r.get('none') or r.get('unsure') or not (CACHE / f'{md5}.npz').exists():
            continue
        rgb = np.asarray(M.work_rgb(M.DATA / man.loc[md5, 'img_path']))
        H, W = rgb.shape[:2]
        data[md5] = dict(rgb=rgb, gt=gt_mask(dict(r, w=W, h=H)), source=r['source'], label=r['label'])
    imgs = np.array(sorted(data)); rng = np.random.RandomState(0); rng.shuffle(imgs)
    fold = {m: i % 5 for i, m in enumerate(imgs)}
    return data, fold


def augment(rgb, gt, rng):
    from PIL import Image
    H, W = gt.shape
    s = rng.uniform(0.5, 1.0); h, w = int(H * s), int(W * s)
    y, x = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
    im = Image.fromarray(rgb[y:y + h, x:x + w]).resize((SIZE, SIZE), Image.BILINEAR)
    m = Image.fromarray(gt[y:y + h, x:x + w].astype(np.uint8) * 255).resize((SIZE, SIZE), Image.NEAREST)
    a, b = np.asarray(im).astype(np.float32) / 255, np.asarray(m) > 127
    if rng.random() < 0.5: a, b = a[:, ::-1], b[:, ::-1]
    if rng.random() < 0.5: a, b = a[::-1], b[::-1]
    a = np.clip(a * rng.uniform(0.7, 1.3) + rng.uniform(-0.1, 0.1), 0, 1)                    # brightness / contrast
    g = a.mean(2, keepdims=True); a = np.clip(g + (a - g) * rng.uniform(0.7, 1.3), 0, 1)     # saturation
    return np.ascontiguousarray(a), np.ascontiguousarray(b)


MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(a, torch):
    return torch.from_numpy(((a - MEAN) / STD).transpose(2, 0, 1).copy())


def train_one(arch, enc, train_ids, data, seed, dev):
    import torch, segmentation_models_pytorch as smp
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = getattr(smp, arch)(encoder_name=enc, encoder_weights='imagenet', classes=1).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    steps = EPOCHS * int(np.ceil(len(train_ids) / BATCH)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    bce = torch.nn.BCEWithLogitsLoss()
    net.train()
    for ep in range(EPOCHS):
        order = rng.permutation(train_ids); tot = 0.0
        for i in range(0, len(order), BATCH):
            ids = order[i:i + BATCH]
            if len(ids) < 2:
                continue
            xs, ys = zip(*[augment(data[m]['rgb'], data[m]['gt'], rng) for m in ids])
            x = torch.stack([to_tensor(a, torch) for a in xs]).to(dev); y = torch.from_numpy(np.stack(ys)[:, None].astype(np.float32)).to(dev)
            with torch.autocast('cuda', dtype=torch.float16):
                o = net(x)
            o = o.float(); p = torch.sigmoid(o)
            dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
            loss = bce(o, y) + dice.mean()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(ids)
        if ep % 10 == 9 or ep == EPOCHS - 1:
            log(f'  {arch} seed {seed} epoch {ep + 1}: loss {tot / len(order):.3f}')
    return net


def predict(net, rgb, torch, dev, prob=False):
    from PIL import Image
    import torch.nn.functional as Fn
    H, W = rgb.shape[:2]
    a = np.asarray(Image.fromarray(rgb).resize((SIZE, SIZE), Image.BILINEAR)).astype(np.float32) / 255
    net.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        x = to_tensor(a, torch)[None].to(dev)
        p = (torch.sigmoid(net(x)) + torch.sigmoid(net(x.flip(3))).flip(3)) / 2                  # + mirror
        p = Fn.interpolate(p.float(), size=(H, W), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
    return (p >= 0.5, p) if prob else p >= 0.5


def cmd_train(a):
    import torch
    from PIL import Image
    dev = 'cuda'
    data, fold = dataset()
    (OUTD / 'preds').mkdir(parents=True, exist_ok=True)
    log(f'{len(data)} labelled photographs; test folds 3-4: {sum(1 for m in fold if fold[m] >= 3)}')
    rows = []
    for name, (arch, enc) in MODELS.items():
        for seed in (0, 1, 2):
            for k in (3, 4):
                tr = np.array([m for m in data if fold[m] != k]); te = [m for m in data if fold[m] == k]
                t0 = time.time(); net = train_one(arch, enc, tr, data, seed, dev)
                for m in te:
                    pm = predict(net, data[m]['rgb'], torch, dev); g = data[m]['gt']
                    inter, union = (pm & g).sum(), (pm | g).sum()
                    rows.append(dict(model=name, seed=seed, fold=k, md5=m, source=data[m]['source'], label=data[m]['label'],
                                     iou=inter / max(union, 1), prec=inter / max(pm.sum(), 1), area=pm.mean()))
                    if seed == 0:
                        Image.fromarray(pm.astype(np.uint8) * 255).save(OUTD / 'preds' / f'{arch}_{m}.png')
                log(f'{name} seed {seed} fold {k}: {len(te)} test photos, mean IoU {np.mean([r["iou"] for r in rows[-len(te):]]):.3f} ({time.time() - t0:.0f} s)')
                pd.DataFrame(rows).to_csv(OUTD / 'per_image.csv', index=False)
                del net; torch.cuda.empty_cache()
    cmd_report(a)


def cmd_report(a):
    d = pd.read_csv(OUTD / 'per_image.csv')
    sel = pd.read_csv(ROOT / 'results' / 'mask_v3' / 'test_per_image.csv')
    out = []
    def summ(df, name, seeds=None):
        r = dict(method=name, source=df.source.iloc[0] if df.source.nunique() == 1 else 'all', n=df.md5.nunique())
        c = df.iou.notna(); r['coverage'] = 100 * c.mean()
        r['iou_mean'] = df.iou[c].mean(); r['iou_median'] = df.iou[c].median(); r['precision'] = df.prec[c].mean()
        r['good'] = 100 * (df.iou[c] >= 0.8).mean(); r['wrong'] = 100 * (df.iou[c] < 0.5).mean()
        r['iou_all_missing0'] = df.iou.fillna(0).mean()
        return r
    for src in ['plantvillage', 'plantcity', 'plantdoc', None]:
        s = sel if src is None else sel[sel.source == src]
        out.append(summ(s, 'Learned selection (ours)'))
        for name in d.model.unique():
            per_seed = []
            for seed in sorted(d.seed.unique()):
                x = d[(d.model == name) & (d.seed == seed)]; x = x if src is None else x[x.source == src]
                per_seed.append(summ(x, name))
            m = pd.DataFrame(per_seed).mean(numeric_only=True).to_dict(); sd = pd.DataFrame(per_seed)[['iou_mean', 'iou_all_missing0']].std().to_dict()
            m.update(method=name, source=src or 'all', iou_mean_sd=sd['iou_mean'], iou_all_sd=sd['iou_all_missing0']); out.append(m)
    S = pd.DataFrame(out); S.to_csv(OUTD / 'summary.csv', index=False)
    print(S.round(3).to_string())


APPLY = {'U-Net (ResNet-34)': 'masks_unet', 'DeepLabV3+ (ResNet-50)': 'masks_dlv3'}


def cmd_apply(a):
    import torch
    from PIL import Image
    import mask_v3 as M
    dev = 'cuda'
    data, _ = dataset()
    man = pd.read_csv(ROOT / 'data' / 'manifest_master.csv')
    field = man[man.source.isin(['plantcity', 'plantdoc'])].drop_duplicates('md5')
    for name, (arch, enc) in MODELS.items():
        out = ROOT / 'data' / APPLY[name]; out.mkdir(parents=True, exist_ok=True)
        log(f'{name}: training on all {len(data)} labelled photographs')
        net = train_one(arch, enc, np.array(sorted(data)), data, 0, dev)
        rows = []
        for i, r in enumerate(field.itertuples()):
            rgb = np.asarray(M.work_rgb(ROOT / 'data' / r.img_path))
            mask, p = predict(net, rgb, torch, dev, prob=True)
            area = float(mask.mean()); conf = float(p[mask].mean()) if mask.any() else 0.0
            ok = area >= 0.02 and conf >= 0.7
            if ok:
                Image.fromarray(mask.astype(np.uint8) * 255).save(out / f'{r.md5}.png')
            rows.append(dict(img_path=r.img_path, md5=r.md5, source=r.source, label=r.label, ok=ok, area=area, conf=conf, n_cand=0, n_sel=0))
            if i % 1000 == 0:
                log(f'  {i}/{len(field)}')
        d = pd.DataFrame(rows); d.to_csv(out / 'index.csv', index=False)
        log(f'{name}: masks accepted for ' + str(d.groupby('source').ok.mean().round(3).to_dict()))
        del net; torch.cuda.empty_cache()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['train', 'report', 'apply'])
    a = ap.parse_args(); {'train': cmd_train, 'report': cmd_report, 'apply': cmd_apply}[a.cmd](a)
