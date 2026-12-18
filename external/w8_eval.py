"""Weight-only 8-bit LeafHybrid (deployed phone model) vs float32 on all leave-one-dataset-out checkpoints (3 splits x 3 seeds),
CPU / ONNX Runtime, evaluation only. Weights of the backbone and lesion blocks: int8, one scale per output channel, restored by
DequantizeLinear; head layers float. Test: up to --n held-out test images per split (same sample as int8_deploy.py), mirror TTA.
Output: results/external/w8_eval.csv (per checkpoint) and printed summary."""
import argparse, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, onnx
from onnx import numpy_helper, helper
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'external'))
import vit_baselines as vb, int8_deploy as D

def weight_only_int8(src, dst):
    m = onnx.load(src); g = m.graph; init = {i.name: i for i in g.initializer}; new = []
    for node in g.node:
        if node.op_type in ('Conv', 'MatMul', 'Gemm') and node.name.startswith(('/patch_embed', '/stages.', '/ms_blocks')) and node.input[1] in init:
            w = node.input[1]; W = numpy_helper.to_array(init[w]).astype(np.float32)
            if W.ndim < 2: continue
            trans = node.op_type == 'Gemm' and any(a.name == 'transB' and a.i == 1 for a in node.attribute)
            axis = 0 if node.op_type == 'Conv' or trans else 1
            red = tuple(i for i in range(W.ndim) if i != axis)
            s = np.maximum(np.abs(W).max(axis=red), 1e-12) / 127
            Q = np.clip(np.round(W / np.expand_dims(s, red)), -127, 127).astype(np.int8)
            g.initializer.remove(init[w]); del init[w]
            g.initializer.extend([numpy_helper.from_array(Q, w + '_q'), numpy_helper.from_array(s.astype(np.float32), w + '_s'),
                                  numpy_helper.from_array(np.zeros_like(s, np.int8), w + '_z')])
            new.append(helper.make_node('DequantizeLinear', [w + '_q', w + '_s', w + '_z'], [w], name=w + '_dq', axis=axis))
    for nd in reversed(new): g.node.insert(0, nd)
    onnx.save(m, dst)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=1500); ap.add_argument('--model', default=D.TAG)
    ap.add_argument('--out', default='w8_eval.csv'); ap.add_argument('--keep', default='', help='folder: keep the PlantDoc-held-out seed-42 fp32 / w8 ONNX files (phone test)')
    ap.add_argument('--no-tta', action='store_true', help='single forward pass (no mirror TTA), as timed on the phone')
    a = ap.parse_args(); D.TAG = a.model
    if a.no_tta:                # reviewer round 7: accuracy of the single-pass model whose latency is reported
        def single(sess, x, bs=64):
            out = []
            for i in range(0, len(x), bs):
                l = sess.run(None, {'image': x[i:i + bs]})[0]; e = np.exp(l - l.max(1, keepdims=True)); out.append(e / e.sum(1, keepdims=True))
            return np.concatenate(out)
        D.probs = single
    vb.import_torch(); torch.set_num_threads(8)
    data = HERE / 'data'; man = vb.read_manifest(data); folds = vb.read_folds(data, man); out = HERE / 'deploy' / 'w8tmp'; out.mkdir(parents=True, exist_ok=True)
    rows = []
    for col in D.SPLITS:
        classes = folds[col]['classes']
        te = vb.test_rows(man, folds, col).sample(frac=1, random_state=0).head(a.n)
        y = te.label.map({k: i for i, k in enumerate(classes)}).values
        for seed in (42, 43, 44):
            vb.set_model(D.TAG); meta, pt = vb.find_trained(vb.train_key(man, col), seed, HERE / 'results' / D.TAG / 'checkpoints')
            c = torch.load(pt, map_location='cpu', weights_only=False); vb.set_species(classes)
            model = vb.build_model(len(classes), pretrained=False)[0]
            model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c['state_dict'].items()}); model.eval()
            f32, w8 = out / 'f32.onnx', out / 'w8.onnx'
            torch.onnx.export(model, torch.randn(1, 3, 224, 224), str(f32), opset_version=17, input_names=['image'], output_names=['logits'],
                              dynamic_axes={'image': {0: 'batch'}, 'logits': {0: 'batch'}}, dynamo=False)
            weight_only_int8(str(f32), str(w8))
            if a.keep and col == 'split_lodo_plantdoc' and seed == 42:
                kd = HERE / a.keep; kd.mkdir(parents=True, exist_ok=True)
                shutil.copy(f32, kd / 'leafhybrid_fp32.onnx'); shutil.copy(w8, kd / 'leafhybrid_w8.onnx')
            X = D.prep([str(data / p) for p in te.img_path], c['mean'], c['std'])
            P32, P8 = D.probs(D.session(f32, 8), X), D.probs(D.session(w8, 8), X)
            s32, s8 = vb.scores(y, P32)[0], vb.scores(y, P8)[0]
            rows.append(dict(split=col, seed=seed, n=len(y), f1_fp32=s32['macro_f1'] * 100, f1_w8=s8['macro_f1'] * 100,
                             acc_fp32=s32['acc'] * 100, acc_w8=s8['acc'] * 100, agreement=float((P32.argmax(1) == P8.argmax(1)).mean()) * 100,
                             size_fp32_MB=f32.stat().st_size / 2 ** 20, size_w8_MB=w8.stat().st_size / 2 ** 20))
            print({k: round(v, 2) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
            pd.DataFrame(rows).to_csv(HERE / 'results' / 'external' / a.out, index=False)
    d = pd.DataFrame(rows); d['diff'] = d.f1_w8 - d.f1_fp32
    print(d.groupby('split')[['f1_fp32', 'f1_w8', 'diff', 'agreement']].mean().round(2))
    print('all 9:', d[['f1_fp32', 'f1_w8', 'diff', 'agreement']].mean().round(2).to_dict(), 'max |diff|', round(d['diff'].abs().max(), 2))

if __name__ == '__main__':
    main()
