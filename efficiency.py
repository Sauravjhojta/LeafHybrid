#!/usr/bin/env python
"""Efficiency of every model: params, GMACs, GPU latency/throughput and CPU latency at 224 px.

    python efficiency.py                    # all models in vit_baselines.MODELS with a timm backbone
    python efficiency.py --models DeiT-S,LeViT-256-BG

Writes results/comparison/efficiency.csv. Run on a GPU node (jobs/14_efficiency.pbs).
The GPU node is shared, so latencies are medians over many repeats; compare them within one run of this script.
Re-parameterizable models (FastViT, RepViT, MobileOne) are fused first, as they would be at deployment.
"""
import argparse, platform, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import timm
from timm.utils.model import reparameterize_model
from torch.utils.flop_counter import FlopCounterMode

import vit_baselines as vb

N_CLASSES = 38


def gmacs(model, x):
    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 2 / 1e9          # FLOPs = 2 x MACs


@torch.inference_mode()
def timed(model, x, reps, warmup, cuda):
    for _ in range(warmup):
        model(x)
    ts = []
    for _ in range(reps):
        if cuda: torch.cuda.synchronize()
        t = time.perf_counter(); model(x)
        if cuda: torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='all')
    ap.add_argument('--cpu-threads', type=int, default=4)
    ap.add_argument('--classes', type=int, default=N_CLASSES, help='head size (our main protocol: 25 classes over 3 crops)')
    ap.add_argument('--out', default=str(vb.HERE / 'results' / 'comparison' / 'efficiency.csv'))
    a = ap.parse_args()
    tags = [t for t, m in vb.MODELS.items() if m['timm']] if a.models == 'all' else [vb.resolve_model(x) for x in a.models.split(',')]
    # one row per backbone: recipe variants share the architecture of their base model
    seen, rows = {}, []
    torch.set_num_threads(a.cpu_threads)
    cuda = torch.cuda.is_available()
    for tag in tags:
        m = vb.MODELS[tag]
        rc = m.get('recipe', {})                   # our layers (leafhead.py) change the architecture: own row
        keys = ('leaf', 'leaf_scales', 'ms', 'prune', 'prune_after', 'prune_score', 'lesion14', 'crophead', 'species')
        leaf = (tuple(rc.get(k) for k in keys) if any(rc.get(k) for k in ('leaf', 'ms', 'prune', 'lesion14', 'crophead')) else None)
        key = (m['timm'], tuple(sorted(m['kw'].items())), leaf)
        if key in seen:
            rows.append({**seen[key], 'model': tag}); continue
        model = timm.create_model(m['timm'], pretrained=False, num_classes=a.classes, **m['kw']).eval()
        if leaf:
            import leafhead
            model = leafhead.wrap_recipe(model, rc).eval()
            if rc.get('crophead'):      # 25 classes over 3 crops, as in the main protocol (crop = index // ceil(n / 3) is enough for timing)
                model.set_crop_map([min(2, i * 3 // a.classes) for i in range(a.classes)])
        if leaf:      # our wrapper: fuse only the pretrained backbone (timm would call our lesion block's `fuse` conv as a method)
            model.backbone = reparameterize_model(model.backbone)
        else:
            model = reparameterize_model(model)
        x1 = torch.randn(1, 3, 224, 224)
        r = {'model': tag, 'timm_name': m['timm'], 'classes': a.classes,
             'params_M': sum(p.numel() for p in model.parameters()) / 1e6,
             'GMACs': gmacs(model, x1)}
        r['cpu_ms_bs1'] = timed(model, x1, reps=30, warmup=5, cuda=False) * 1e3
        if cuda:      # fp16 mixed precision (autocast, float32 weights) for every model, as in training and testing
            class AC(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, x):
                    with torch.autocast('cuda', dtype=torch.float16):
                        return self.m(x)
            g = AC(model.cuda()).eval()
            r['gpu_ms_bs1'] = timed(g, x1.cuda(), reps=200, warmup=30, cuda=True) * 1e3
            xb = torch.randn(128, 3, 224, 224, device='cuda')
            r['gpu_img_per_s_bs128'] = 128 / timed(g, xb, reps=30, warmup=5, cuda=True)
            r['gpu_peak_mem_MB_bs128'] = torch.cuda.max_memory_allocated() / 2**20
            torch.cuda.reset_peak_memory_stats(); del g, xb; torch.cuda.empty_cache()
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        seen[key] = r; rows.append(r)
    df = pd.DataFrame(rows)
    df['cpu'] = platform.processor() or platform.machine()
    df['cpu_threads'] = a.cpu_threads
    df['gpu'] = torch.cuda.get_device_name() if cuda else ''
    df['measured_at'] = pd.Timestamp.now().isoformat(timespec='seconds')
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(a.out, index=False)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
