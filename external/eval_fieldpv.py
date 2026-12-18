"""Score saved PlantVillage-only checkpoints on Field-PV (Gui et al. 2021), the classes our label space shares with it.
Usage: python external/eval_fieldpv.py MODEL[,MODEL...]   (CPU is enough: 336 images)"""
import sys, glob, json, re
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import vit_baselines as vb
from PIL import Image, ImageOps
import torchvision.transforms as T

FPV = HERE.parent / 'benchmarks' / 'fieldpv' / 'Field-PV'
MAP = {'02': 'Apple__scab', '03': 'Apple__black_rot', '04': 'Apple__cedar_apple_rust', '05': 'Apple__healthy',
       '09': 'Corn__gray_leaf_spot', '10': 'Corn__common_rust', '11': 'Corn__healthy', '12': 'Corn__northern_leaf_blight',
       '29': 'Tomato__bacterial_spot', '30': 'Tomato__early_blight', '31': 'Tomato__healthy', '32': 'Tomato__late_blight',
       '33': 'Tomato__leaf_mold', '34': 'Tomato__septoria_leaf_spot', '35': 'Tomato__spider_mites',
       '36': 'Tomato__target_spot', '37': 'Tomato__mosaic_virus', '38': 'Tomato__yellow_leaf_curl_virus'}
# Gui et al. 2021, Table 3: (n, baseline acc, improved acc) per class
GUI = {'02': (32, .6250, .6563), '03': (19, .2631, .7368), '04': (12, 0, .5833), '05': (9, .4444, .8888),
       '09': (22, .8636, .9545), '10': (15, .4, .6667), '11': (28, 1, 1), '12': (17, .6470, .5882),
       '29': (10, 0, .6), '30': (19, .3157, .8421), '31': (11, 0, .2727), '32': (28, .5714, .8929),
       '33': (17, .2941, .8235), '34': (17, .2352, 1), '35': (11, 0, .0909), '36': (11, 0, 0), '37': (8, 0, .125),
       '38': (37, .3783, .9469)}


def items():
    rows = []
    for d in sorted(FPV.iterdir()):
        if d.name[:2] in MAP:
            rows += [(str(f), MAP[d.name[:2]]) for f in sorted(d.iterdir())]
    return rows


def main():
    vb.import_torch()
    rows = items()
    n = sum(v[0] for v in GUI.values())
    print(f'Field-PV shared classes: {len(MAP)} classes, {len(rows)} images (paper table: {n})')
    print(f'Gui et al. on these classes (from their Table 3, 38-class model): baseline {sum(a*b for a,b,_ in GUI.values())/n*100:.1f}  '
          f'improved {sum(a*c for a,_,c in GUI.values())/n*100:.1f}  | macro recall improved {np.mean([c for *_, c in GUI.values()])*100:.1f}')
    out = []
    for tag in sys.argv[1].split(','):
        cks = sorted(set(glob.glob(str(HERE / 'results' / tag / 'checkpoints' / f'{tag}__split_xfer_plantvillage_to_*__s*.pt'))))
        seen = set()
        for ck in cks:
            seed = int(re.search(r'__s(\d+)\.pt$', ck).group(1))
            if seed in seen:
                continue
            seen.add(seed)
            c = torch.load(ck, map_location='cpu', weights_only=False)
            classes = c['classes']
            vb.set_model(tag)
            if vb.RECIPE.get('species'):
                vb.set_species(classes)
            model = vb.build_model(len(classes), pretrained=False)[0]
            model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c['state_dict'].items()})
            model.eval()
            tf = T.Compose([T.Resize(int(round(224 / 0.875))), T.CenterCrop(224), T.ToTensor(), T.Normalize(c['mean'], c['std'])])
            P = []
            with torch.no_grad():
                for i in range(0, len(rows), 32):
                    x = torch.stack([tf(ImageOps.exif_transpose(Image.open(p)).convert('RGB')) for p, _ in rows[i:i + 32]])
                    p = model(x).softmax(1)
                    p = (p + model(torch.flip(x, dims=[3])).softmax(1)) / 2
                    P.append(p)
            P = torch.cat(P).numpy()
            y = np.array([classes.index(l) for _, l in rows])
            sc, (present, prec, rec, f1, sup) = vb.scores(y, P)
            print(f'{tag:28s} s{seed}  acc {sc["acc"]*100:5.1f}  macro-F1 {sc["macro_f1"]*100:5.1f}  balanced acc {sc["balanced_acc"]*100:5.1f}', flush=True)
            out.append({'model': tag, 'seed': seed, 'n': len(rows), **sc,
                        **{f'recall__{classes[k]}': r for k, r in zip(present, rec)}})
    df = pd.DataFrame(out)
    dst = HERE / 'results' / 'external'; dst.mkdir(exist_ok=True)
    f = dst / 'fieldpv_shared18.csv'
    if f.exists():
        df = pd.concat([pd.read_csv(f), df]).drop_duplicates(['model', 'seed'], keep='last')
    df.to_csv(f, index=False)
    print(df.groupby('model')[['acc', 'macro_f1', 'balanced_acc']].agg(['mean', 'std']).mul(100).round(1).to_string())


if __name__ == '__main__':
    main()
