"""Issue 6 (deployment part): 8-bit version of the final model, CPU only (evaluation only).
Dynamic int8 quantization of every nn.Linear (attention and MLP weights; convolutions stay float32), as available in
PyTorch without calibration data. For the three leave-one-dataset-out models (seed 42) the full float32 and int8 models are
compared on the same test images (up to --n per split): macro-F1, accuracy, prediction agreement; plus file size of the
weights and single-image CPU latency (--threads threads).
Usage: python external/quantize_final.py [--n 1500] [--threads 4]
Output: results/external/quantization.csv"""
import argparse, io, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'external'))
import vit_baselines as vb
from eval_checks import probs

TAG = 'LeafHybrid-11M-B-LESCROP'


def size_mb(model):
    b = io.BytesIO(); torch.save(model.state_dict(), b); return b.tell() / 2 ** 20


@torch.inference_mode()
def latency(model, reps=40, warm=5):
    x = torch.randn(1, 3, 224, 224)
    for _ in range(warm):
        model(x)
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); model(x); ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1500); ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    vb.import_torch()
    data = HERE / 'data'
    man = vb.read_manifest(data); folds = vb.read_folds(data, man)
    rows = []
    for col in ['split_lodo_plantvillage', 'split_lodo_plantcity', 'split_lodo_plantdoc']:
        te = vb.test_rows(man, folds, col).sample(frac=1, random_state=0).head(a.n)
        classes = folds[col]['classes']; y = te.label.map({c: i for i, c in enumerate(classes)}).values
        paths = [str(data / p) for p in te.img_path]
        vb.set_model(TAG)
        meta, pt = vb.find_trained(vb.train_key(man, col), 42, HERE / 'results' / TAG / 'checkpoints')
        c = torch.load(pt, map_location='cpu', weights_only=False)
        vb.set_species(classes)      # crop map of the crop -> disease head
        model = vb.build_model(len(classes), pretrained=False)[0]
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c['state_dict'].items()})
        model.eval()
        q = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8).eval()
        P32 = probs(model, paths, c['mean'], c['std'], 'cpu', bs=64, workers=4)
        P8 = probs(q, paths, c['mean'], c['std'], 'cpu', bs=64, workers=4)
        s32, s8 = vb.scores(y, P32)[0], vb.scores(y, P8)[0]
        r = dict(split=col, n=len(y), f1_fp32=s32['macro_f1'] * 100, f1_int8=s8['macro_f1'] * 100, acc_fp32=s32['acc'] * 100,
                 acc_int8=s8['acc'] * 100, agreement=float((P32.argmax(1) == P8.argmax(1)).mean()) * 100,
                 size_fp32_MB=size_mb(model), size_int8_MB=size_mb(q), cpu_ms_fp32=latency(model), cpu_ms_int8=latency(q),
                 threads=a.threads)
        rows.append(r); print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        pd.DataFrame(rows).to_csv(HERE / 'results' / 'external' / 'quantization.csv', index=False)


if __name__ == '__main__':
    main()
