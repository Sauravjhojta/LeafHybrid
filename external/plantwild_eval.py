"""Second external benchmark: PlantWild (Wei et al., in-the-wild web photographs; CC BY-NC-ND 4.0), evaluation only.

The 17 PlantWild classes that exist in our label space are mapped to our classes; apple mosaic virus and corn smut have no
counterpart and are left out. Images that duplicate any image of our three datasets (exact MD5, or dHash distance <= 4 with the
same dHash routine that built our manifest) are removed, so no test image was seen in training. Every model is tested with its
9 leave-one-dataset-out checkpoints (3 held-out datasets x 3 seeds): none of them saw PlantWild. A PlantWild class that a
checkpoint was not trained on is left out for that checkpoint (as in our own test sets).
Usage (GPU job): python external/plantwild_eval.py [--models a,b] [--limit N]
Output: results/external/plantwild.csv (per checkpoint), results/external/plantwild_images.csv (kept images and duplicates)"""
import argparse, hashlib, io, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'external'))
import vit_baselines as vb
from eval_checks import probs
from PIL import Image, ImageOps, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

# PlantWild root folder (the one that contains images/<class>/); set PLANTWILD_DIR or put it in external_data/plantwild
PW = Path(os.environ.get('PLANTWILD_DIR', HERE / 'external_data' / 'plantwild'))
MAP = {'apple black rot': 'Apple__black_rot', 'apple leaf': 'Apple__healthy', 'apple rust': 'Apple__cedar_apple_rust',
       'apple scab': 'Apple__scab', 'corn gray leaf spot': 'Corn__gray_leaf_spot', 'corn leaf': 'Corn__healthy',
       'corn northern leaf blight': 'Corn__northern_leaf_blight', 'corn rust': 'Corn__common_rust',
       'tomato bacterial leaf spot': 'Tomato__bacterial_spot', 'tomato early blight': 'Tomato__early_blight',
       'tomato late blight': 'Tomato__late_blight', 'tomato leaf': 'Tomato__healthy', 'tomato leaf mold': 'Tomato__leaf_mold',
       'tomato mosaic virus': 'Tomato__mosaic_virus', 'tomato septoria leaf spot': 'Tomato__septoria_leaf_spot',
       'tomato yellow leaf curl virus': 'Tomato__yellow_leaf_curl_virus'}
MODELS = ['LeafHybrid-11M-B-LESCROP', 'LeafHybrid-11M-B-LESION', 'LeafHybrid-11M-B-CROP', 'LeafHybrid-11M', 'TinyViT-11M-BGF-V3',
          'TinyViT-11M', 'DINOv2-ViT-B14', 'DINOv2-B-PROBE', 'DINOv2-B-LORA', 'ViT-B16', 'Swin-B', 'BEiT-B', 'CLIP-ViT-B16', 'Swin-T',
          'MaxViT-T', 'DeiT-S', 'DeiT-S-BGF-V3', 'DeiT-Ti', 'MobileViT-S', 'PlantXViT', 'ResNet18-BGF-V3', 'EfficientNet-B0-BGF-V3',
          'EffFormerV2-S2-BGF-V3']
LODO = ['split_lodo_plantvillage', 'split_lodo_plantcity', 'split_lodo_plantdoc']


def hashes(path):
    """MD5 of the file and the 64-bit dHash exactly as in the manifest notebook (short side 320 if larger, 9x8 grey)."""
    data = open(path, 'rb').read()
    md5 = hashlib.md5(data).hexdigest()
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    w, h = im.size; s = 320 / min(w, h)
    if s < 1:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    g = np.asarray(im.convert('L').resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return md5, int.from_bytes(np.packbits(bits).tobytes(), 'big')


def image_list():
    rows = []
    for d in sorted((PW / 'images').iterdir()):
        if d.name in MAP:
            rows += [dict(path=str(f), pw_class=d.name, label=MAP[d.name]) for f in sorted(d.iterdir()) if f.is_file()]
    return pd.DataFrame(rows)


def dedup(df, man):
    H = []; M = []; bad = []
    for p in df.path:
        try:
            m, h = hashes(p); M.append(m); H.append(h); bad.append(False)
        except Exception:
            M.append(''); H.append(0); bad.append(True)
    df = df.assign(md5=M, dhash=H, unreadable=bad)
    ref = np.array([int(x, 16) for x in man.dhash.astype(str).str.zfill(16)], dtype=np.uint64)
    q = np.array(df.dhash.values, dtype=np.uint64)
    mind = np.empty(len(q), dtype=np.int64)
    for i in range(0, len(q), 256):
        x = np.bitwise_xor(q[i:i + 256, None], ref[None, :])
        cnt = np.unpackbits(x.view(np.uint8).reshape(x.shape + (8,)), axis=-1).sum(-1)
        mind[i:i + 256] = cnt.min(1)
    df['min_dhash_dist'] = mind
    df['dup_md5'] = df.md5.isin(set(man.md5))
    df['keep'] = ~df.unreadable & ~df.dup_md5 & (df.min_dhash_dist > 4)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=','.join(MODELS)); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='plantwild.csv', help='result file name in results/external/')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    vb.import_torch()
    data = HERE / 'data'
    man = vb.read_manifest(data); folds = vb.read_folds(data, man)
    out = HERE / 'results' / 'external'
    imgs_f = out / 'plantwild_images.csv'
    if imgs_f.exists() and not a.limit:
        df = pd.read_csv(imgs_f)
    else:
        df = image_list()
        if a.limit:
            df = df.groupby('label', group_keys=False).head(max(1, a.limit // 16)).reset_index(drop=True)
        df = dedup(df, man)
        if not a.limit:
            df.to_csv(imgs_f, index=False)
    print(f'PlantWild: {len(df)} images of {df.label.nunique()} mapped classes; removed {(~df.keep).sum()} '
          f'(exact copies {df.dup_md5.sum()}, near copies {((df.min_dhash_dist <= 4) & ~df.dup_md5).sum()}, unreadable {df.unreadable.sum()})', flush=True)
    df = df[df.keep].reset_index(drop=True)
    rows = []
    for tag in a.models.split(','):
        if tag not in vb.MODELS:
            continue
        for col in LODO:
            classes = folds[col]['classes']
            sub = df[df.label.isin(classes)].reset_index(drop=True)
            y = sub.label.map({c: i for i, c in enumerate(classes)}).values
            for seed in (42, 43, 44):
                vb.set_model(tag)
                meta, pt = vb.find_trained(vb.train_key(man, col), seed, HERE / 'results' / tag / 'checkpoints')
                if pt is None:
                    print(f'no checkpoint: {tag} {col} s{seed}', flush=True); continue
                c = torch.load(pt, map_location='cpu', weights_only=False)
                assert c['classes'] == classes
                vb.set_species(classes)
                model = vb.build_model(len(classes), pretrained=False)[0]
                model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c['state_dict'].items()})
                model.to(a.device)
                if vb.RECIPE.get('crophead') == 'hilead':
                    model.hard = True        # HiLeaD baseline: hard routing at test time, as in training's evaluation
                P = probs(model, list(sub.path), c['mean'], c['std'], a.device)
                sc = vb.scores(y, P)[0]
                rows.append(dict(model=tag, split=col, seed=seed, n=len(y), classes=len(set(y)), acc=sc['acc'] * 100,
                                 macro_f1=sc['macro_f1'] * 100, balanced_acc=sc.get('balanced_acc', np.nan) * 100 if 'balanced_acc' in sc else np.nan))
                print(f'{tag} {col} s{seed}: acc {rows[-1]["acc"]:.1f} macro-F1 {rows[-1]["macro_f1"]:.1f} (n={len(y)})', flush=True)
                pd.DataFrame(rows).to_csv(out / (a.out if not a.limit else 'plantwild_dryrun.csv'), index=False)
                del model; torch.cuda.empty_cache() if a.device != 'cpu' else None
    r = pd.DataFrame(rows)
    if len(r):
        print('\n===== PlantWild (mean over the 9 LODO checkpoints) =====')
        print(r.groupby('model')[['acc', 'macro_f1']].agg(['mean', 'std']).round(1).sort_values(('macro_f1', 'mean'), ascending=False).to_string())


if __name__ == '__main__':
    main()
