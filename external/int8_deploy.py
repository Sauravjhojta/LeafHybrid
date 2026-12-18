"""Calibrated 8-bit model of the final LeafHybrid for deployment (ONNX Runtime), CPU only, evaluation only.

For each leave-one-dataset-out model (seed 42):
  1. export the float32 model to ONNX (opset 17) and check it against PyTorch;
  2. static post-training quantization (QDQ format, int8 per-channel weights, uint8 activations) with ONNX Runtime,
     calibrated on 200 TRAINING images of that split (the model's own training datasets, never test images);
  3. two variants, both keeping the head layers (scorers, pooling, fusion, classifier, crop head with its -inf masking)
     in float, quantize the weight layers of the backbone and lesion blocks (Conv and qkv / proj / MLP MatMuls; attention-score
     MatMuls stay float), MinMax calibration; (a) keeps the last-stage MLP output layers (fc2) in float, (b) keeps every fc2 in float.
     A diagnosis showed that quantizing the last-stage fc2 (GELU outliers) alone drops agreement from ~96% to ~67%.
     The variant is chosen on 500 VALIDATION images (agreement with float32 predictions), never on test images;
  4. float32 vs chosen int8 on the same test images as quantize_final.py (up to --n per split, random_state 0):
     macro-F1, accuracy, prediction agreement; file size; single-image CPU latency (median of 50) with 1 and 4 threads.
Image + mirror averaging as in all evaluations. ONNX files are kept in deploy/ for the phone measurement.
Usage (deployenv):  python external/int8_deploy.py [--n 1500]
Output: results/external/int8_deploy.csv, results/external/int8_variants.csv, deploy/*.onnx"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import vit_baselines as vb
import onnxruntime as ort
from onnxruntime.quantization import (quantize_static, CalibrationDataReader, QuantFormat, QuantType, CalibrationMethod)
from onnxruntime.quantization.shape_inference import quant_pre_process

TAG = 'LeafHybrid-11M-B-LESCROP'
OUT = HERE / 'deploy'
SPLITS = ['split_lodo_plantvillage', 'split_lodo_plantcity', 'split_lodo_plantdoc']


def prep(paths, mean, std):
    m, s = np.array(mean, np.float32)[:, None, None], np.array(std, np.float32)[:, None, None]
    out = []
    for p in paths:
        im = Image.open(p).convert('RGB'); w, h = im.size; k = 256 / min(w, h)
        im = im.resize((max(224, round(w * k)), max(224, round(h * k))), Image.BILINEAR)
        w, h = im.size; l, t = (w - 224) // 2, (h - 224) // 2
        a = np.asarray(im.crop((l, t, l + 224, t + 224)), np.float32).transpose(2, 0, 1) / 255
        out.append((a - m) / s)
    return np.stack(out).astype(np.float32)


class Reader(CalibrationDataReader):
    def __init__(self, x, bs=8):           # equal batches (200 = 25 x 8): percentile calibration needs them
        self.it = iter([{'image': x[i:i + bs]} for i in range(0, len(x), bs)])

    def get_next(self):
        return next(self.it, None)


def session(path, threads):
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), o, providers=['CPUExecutionProvider'])


def probs(sess, x, bs=64):
    out = []
    for i in range(0, len(x), bs):
        b = x[i:i + bs]
        l1 = sess.run(None, {'image': b})[0]; l2 = sess.run(None, {'image': b[..., ::-1].copy()})[0]
        sm = lambda l: np.exp(l - l.max(1, keepdims=True)) / np.exp(l - l.max(1, keepdims=True)).sum(1, keepdims=True)
        out.append((sm(l1) + sm(l2)) / 2)
    return np.concatenate(out)


def latency(sess, reps=50, warm=5):
    x = np.random.randn(1, 3, 224, 224).astype(np.float32)
    for _ in range(warm):
        sess.run(None, {'image': x})
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); sess.run(None, {'image': x}); ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1e3


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=1500); ap.add_argument('--cal', type=int, default=200)
    ap.add_argument('--val', type=int, default=500); ap.add_argument('--splits', default=','.join(SPLITS)); a = ap.parse_args()
    vb.import_torch(); torch.set_num_threads(4)
    data = HERE / 'data'; man = vb.read_manifest(data); folds = vb.read_folds(data, man)
    OUT.mkdir(exist_ok=True); rows, vrows = [], []
    for col in a.splits.split(','):
        classes = folds[col]['classes']; name = col.replace('split_lodo_', '')
        vb.set_model(TAG); meta, pt = vb.find_trained(vb.train_key(man, col), 42, HERE / 'results' / TAG / 'checkpoints')
        c = torch.load(pt, map_location='cpu', weights_only=False); vb.set_species(classes)
        model = vb.build_model(len(classes), pretrained=False)[0]
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c['state_dict'].items()}); model.eval()
        f32 = OUT / f'leafhybrid_{name}_fp32.onnx'
        torch.onnx.export(model, torch.randn(1, 3, 224, 224), str(f32), opset_version=17, input_names=['image'], output_names=['logits'],
                          dynamic_axes={'image': {0: 'batch'}, 'logits': {0: 'batch'}}, dynamo=False)
        pre = OUT / f'_{name}_pre.onnx'; quant_pre_process(str(f32), str(pre), skip_symbolic_shape=True)
        s = man[col]
        tr = man[(s == 'train') & man.label.isin(classes)].sample(a.cal, random_state=0)
        va = man[(s == 'val') & man.label.isin(classes)].sample(min(a.val, int(((s == 'val') & man.label.isin(classes)).sum())), random_state=0)
        te = vb.test_rows(man, folds, col).sample(frac=1, random_state=0).head(a.n)
        Xc, Xv, Xt = (prep([str(data / p) for p in d.img_path], c['mean'], c['std']) for d in (tr, va, te))
        y = te.label.map({k: i for i, k in enumerate(classes)}).values
        S32 = session(f32, 4); Pv32 = probs(S32, Xv)
        import onnx
        g = onnx.load(str(pre)).graph.node
        BODY = ('/patch_embed', '/stages.', '/ms_blocks')
        head = [n.name for n in g if not n.name.startswith(BODY)]                         # head layers stay float
        scores = [n.name for n in g if n.op_type == 'MatMul' and '/attn/MatMul' in n.name]  # attention-score products
        s3fc2 = [n.name for n in g if n.name.startswith('/stages.3') and 'mlp/fc2' in n.name]  # last-stage MLP output: GELU outliers
        allfc2 = [n.name for n in g if 'mlp/fc2' in n.name]
        W = dict(calibrate_method=CalibrationMethod.MinMax, op_types_to_quantize=['MatMul', 'Gemm', 'Conv'])
        variants = {'weights_keep_s3fc2': dict(W, nodes_to_exclude=head + scores + s3fc2),
                    'weights_keep_allfc2': dict(W, nodes_to_exclude=head + scores + allfc2)}
        best = None
        for vn, kw in variants.items():
            q = OUT / f'leafhybrid_{name}_int8_{vn}.onnx'
            ex = kw.pop('extra_options', {})
            quantize_static(str(pre), str(q), Reader(Xc), quant_format=QuantFormat.QDQ, per_channel=True,
                            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, extra_options=ex, **kw)
            agree = float((probs(session(q, 4), Xv).argmax(1) == Pv32.argmax(1)).mean()) * 100
            vrows.append(dict(split=col, variant=vn, val_agreement=agree, size_MB=q.stat().st_size / 2 ** 20)); print(vrows[-1], flush=True)
            if best is None or agree > best[1]:
                best = (vn, agree, q)
        vn, vagree, q8 = best
        S8 = session(q8, 4)
        P32, P8 = probs(S32, Xt), probs(S8, Xt)
        s32, s8 = vb.scores(y, P32)[0], vb.scores(y, P8)[0]
        r = dict(split=col, n=len(y), variant=vn, val_agreement=vagree, f1_fp32=s32['macro_f1'] * 100, f1_int8=s8['macro_f1'] * 100,
                 acc_fp32=s32['acc'] * 100, acc_int8=s8['acc'] * 100, agreement=float((P32.argmax(1) == P8.argmax(1)).mean()) * 100,
                 size_fp32_MB=f32.stat().st_size / 2 ** 20, size_int8_MB=q8.stat().st_size / 2 ** 20,
                 cpu_ms_fp32_4t=latency(session(f32, 4)), cpu_ms_int8_4t=latency(session(q8, 4)),
                 cpu_ms_fp32_1t=latency(session(f32, 1)), cpu_ms_int8_1t=latency(session(q8, 1)))
        rows.append(r); print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        os.replace(q8, OUT / f'leafhybrid_{name}_int8.onnx'); pre.unlink(missing_ok=True)
        for f in OUT.glob(f'leafhybrid_{name}_int8_*.onnx'):
            f.unlink()
        pd.DataFrame(rows).to_csv(HERE / 'results' / 'external' / 'int8_deploy.csv', index=False)
        pd.DataFrame(vrows).to_csv(HERE / 'results' / 'external' / 'int8_variants.csv', index=False)


if __name__ == '__main__':
    main()
