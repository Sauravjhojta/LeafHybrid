#!/usr/bin/env python
"""Segment-then-classify reference: re-test saved checkpoints on test images whose background is removed with the
offline leaf masks (no training). Answers "would running a segmenter before the classifier help?".

Masks: PlantVillage = leaf_mask() lab masks (data/masks/), PlantCity / PlantDoc = field masks (data/masks_v3/ by
default, or the older DSAL ones). Only masks that passed their quality gate (index ok=True) are used; a test image
without a usable mask is passed through unchanged, as a real segment-then-classify pipeline would have to.

Conditions (background = outside the mask):
    orig   unchanged image (must reproduce the stored test macro-F1: sanity check)
    black  background set to black (Terzi 2026 style)
    blur   background heavily blurred (closer to the training-time bg swap)
    crop   crop to the mask's bounding box (+10% margin), background black

    python seg_classify.py run --models DeiT-S,DeiT-S-BG,DeiT-S-BGF          # GPU, via jobs/21_seg_classify.pbs
    python seg_classify.py run --models DeiT-S-BGF --limit 64 --max-runs 2   # smoke
    python seg_classify.py report                                            # tables -> results/seg_classify/<masks>/report.md
Output: results/seg_classify/<masks>/runs.csv (one row per model x split x seed x condition) + report.md.
"""
import argparse, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vit_baselines as vb   # noqa: E402

CONDS = ['orig', 'black', 'blur', 'crop']
FIELD_DIRS = {'v3': ('masks_v3', ''), 'fg': ('masks_dsal', '_fg'), 'center': ('masks_dsal', '')}


def mask_table(data, field):
    """{img_path: mask png} for every test-usable mask, plus per-source coverage of the field index."""
    out = {}
    lab = pd.read_csv(data / 'masks' / 'index.csv', dtype={'md5': str})
    lab = lab[lab.ok.astype(bool)]
    out.update({p: str(data / 'masks' / f'{h}.png') for p, h in zip(lab.img_path, lab.md5)})
    ddir, suffix = FIELD_DIRS[field]
    fi = pd.read_csv(data / ddir / 'index.csv', dtype={'md5': str}).drop_duplicates('md5', keep='last')
    fi = fi[~fi.source.isin(vb.BG_SOURCES)]
    ok = fi[fi.ok.astype(bool)]
    out.update({p: str(data / ddir / f'{h}{suffix}.png') for p, h in zip(ok.img_path, ok.md5)})
    return out, fi


class SegDS:
    """Test images with the background removed according to `cond` (unchanged when there is no mask)."""
    def __init__(self, paths, y, tf, masks, cond):
        self.p, self.y, self.tf, self.m, self.cond = paths, y, tf, masks, cond

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        from PIL import Image, ImageFile, ImageFilter
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        im = Image.open(self.p[i]).convert('RGB')
        if self.cond != 'orig' and self.m[i]:
            m = Image.open(self.m[i]).convert('L')
            if m.size != im.size:
                m = m.resize(im.size, Image.NEAREST)
            soft = m.filter(ImageFilter.GaussianBlur(1.2))
            bg = (im.filter(ImageFilter.GaussianBlur(max(im.size) / 20)) if self.cond == 'blur'
                  else Image.new('RGB', im.size, (0, 0, 0)))
            im = Image.composite(im, bg, soft)
            if self.cond == 'crop':
                a = np.asarray(m) > 127
                if a.any():
                    ys, xs = np.where(a)
                    W, H = im.size
                    mx, my = 0.1 * (xs.max() - xs.min() + 1), 0.1 * (ys.max() - ys.min() + 1)
                    box = (max(0, int(xs.min() - mx)), max(0, int(ys.min() - my)),
                           min(W, int(xs.max() + mx) + 1), min(H, int(ys.max() + my) + 1))
                    im = im.crop(box)
        return self.tf(im), self.y[i]


def cmd_run(a):
    data, out_root = (HERE / 'data').resolve(), (HERE / 'results').resolve()
    odir = out_root / 'seg_classify' / a.field_masks
    odir.mkdir(parents=True, exist_ok=True)
    runs_csv = odir / ('runs_smoke.csv' if a.limit else 'runs.csv')
    done = set()
    if runs_csv.exists() and not a.redo:
        d = pd.read_csv(runs_csv)
        done = set(zip(d.model, d.split_column, d.seed))
    vb.import_torch()
    torch = vb.torch
    if not torch.cuda.is_available():
        sys.exit('no GPU visible: submit jobs/21_seg_classify.pbs')
    man = vb.read_manifest(data)
    folds = vb.read_folds(data, man)
    masks, fi = mask_table(data, a.field_masks)
    n_field = (~man.drop_duplicates('md5').source.isin(vb.BG_SOURCES)).sum()
    vb.log(f'field masks {a.field_masks}: index covers {len(fi):,}/{n_field:,} field photos, '
           f'{int(fi.ok.astype(bool).sum()):,} pass the gate')
    if len(fi) < n_field:
        vb.log('WARNING: field mask index incomplete; photos without a mask are passed through unchanged')

    for tag in a.models.split(','):
        vb.setup_model(SimpleNamespace(model=tag, batch_size=0, workers=a.workers,
                                       data_dir=str(data), out_dir=str(out_root)))
        if not vb.RESULTS_CSV.exists():
            vb.log(f'{tag}: no results, skipped'); continue
        res = pd.read_csv(vb.RESULTS_CSV).sort_values(['split_column', 'seed'])
        if a.max_runs:
            res = res.head(a.max_runs)
        for r in res.itertuples():
            if (tag, r.split_column, int(r.seed)) in done:
                continue
            classes = folds[r.split_column]['classes']; c2i = {c: i for i, c in enumerate(classes)}
            meta, pt = vb.find_trained(vb.train_key(man, r.split_column), int(r.seed))
            if pt is None:
                vb.log(f'{tag} {r.split_column} s{r.seed}: no checkpoint, skipped'); continue
            te = vb.test_rows(man, folds, r.split_column)
            if a.limit:
                te = te.sample(min(a.limit, len(te)), random_state=0).reset_index(drop=True)
            ck = torch.load(pt, map_location='cpu')
            assert list(ck['classes']) == list(classes), f'class order differs: {pt}'
            model, mean, std = vb.build_model(len(classes), pretrained=False)
            model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck['state_dict'].items()})
            model = model.cuda()
            _, tf_ev = vb.make_transforms(mean, std)
            paths = [str(data / x) for x in te.img_path]
            mlist = [masks.get(x, '') for x in te.img_path]
            has = np.array([bool(m) for m in mlist])
            y = te.label.map(c2i).values.astype(int)
            rows = []
            for cond in CONDS:
                dl = vb.loader(SegDS(paths, y, tf_ev, mlist, cond), False, int(r.seed))
                P, Y = vb.predict(model, dl, tta=vb.TTA_FLIP)
                sc, _ = vb.scores(Y, P)
                sub = vb.scores(Y[has], P[has])[0]['macro_f1'] if has.sum() else np.nan
                rows.append(dict(model=tag, split_column=r.split_column, seed=int(r.seed),
                                 test_source=folds[r.split_column]['test_source'], cond=cond, field_masks=a.field_masks,
                                 macro_f1=sc['macro_f1'], acc=sc['acc'], macro_f1_masked_only=sub,
                                 n_test=len(te), n_masked=int(has.sum()),
                                 stored_macro_f1=r.test_macro_f1 if not a.limit else np.nan))
                vb.log(f'{tag} {r.split_column} s{r.seed} {cond:5s}: macro-F1 {sc["macro_f1"]:.4f} '
                       f'(masked {has.sum()}/{len(te)})')
            o = rows[0]
            if not a.limit and abs(o['macro_f1'] - o['stored_macro_f1']) > 0.005:
                vb.log(f'WARNING: orig {o["macro_f1"]:.4f} differs from stored {o["stored_macro_f1"]:.4f}')
            old = [pd.read_csv(runs_csv)] if runs_csv.exists() else []
            pd.concat(old + [pd.DataFrame(rows)], ignore_index=True) \
              .drop_duplicates(['model', 'split_column', 'seed', 'cond'], keep='last').to_csv(runs_csv, index=False)
            del model; vb.gc.collect(); torch.cuda.empty_cache()
    cmd_report(a)


def md(df, index=True):
    """Markdown table without the tabulate package (not in vitenv)."""
    df = df.reset_index() if index else df
    if isinstance(df, pd.Series):
        df = df.to_frame()
    h = [str(c) for c in df.columns]
    return '\n'.join(['| ' + ' | '.join(h) + ' |', '|' + '---|' * len(h)] +
                      ['| ' + ' | '.join('' if v != v else str(v) for v in r) + ' |' for r in df.itertuples(index=False)])


def kind(col):
    return 'in-domain' if 'indomain' in col else 'LODO' if 'lodo' in col else 'transfer'


def cmd_report(a):
    from scipy.stats import wilcoxon
    odir = HERE / 'results' / 'seg_classify' / a.field_masks
    runs_csv = odir / ('runs_smoke.csv' if a.limit else 'runs.csv')
    if not runs_csv.exists():
        sys.exit(f'{runs_csv} missing: run first')
    d = pd.read_csv(runs_csv)
    d['kind'] = d.split_column.map(kind)
    L = [f'# Segment-then-classify reference ({a.field_masks} field masks)\n',
         'Saved checkpoints re-tested with the background removed by the offline leaf masks (no training). '
         'Images without a usable mask are passed through unchanged. Macro-F1 %, mean over runs.\n']
    cov = d[d.cond == 'orig'].drop_duplicates(['split_column']).assign(coverage=lambda x: x.n_masked / x.n_test)
    L.append('## Mask coverage of the test sets\n\n' + cov.groupby('test_source').coverage.mean().mul(100).round(1)
             .rename('% test images with a mask').to_frame().pipe(md) + '\n')
    orig = d[d.cond == 'orig']
    if orig.stored_macro_f1.notna().any():
        dev = (orig.macro_f1 - orig.stored_macro_f1).abs().max()
        L.append(f'Sanity check: `orig` vs stored test macro-F1, max difference {dev * 100:.2f} pp.\n')
    for col, title in [('macro_f1', 'All test images'), ('macro_f1_masked_only', 'Only test images that have a mask')]:
        t = d.pivot_table(index=['model', 'kind'], columns='cond', values=col, aggfunc='mean')[CONDS].mul(100).round(1)
        n = d[d.cond == 'orig'].groupby(['model', 'kind']).size().rename('runs')
        L.append(f'## {title}\n\n' + md(t.join(n)) + '\n')
    L.append('## Paired change vs orig, cross-domain runs (LODO + transfer), all test images\n')
    rows = []
    for m, g in d[d.kind != 'in-domain'].groupby('model'):
        w = g.pivot_table(index=['split_column', 'seed'], columns='cond', values='macro_f1')
        for c in CONDS[1:]:
            diff = (w[c] - w['orig']).dropna()
            p = wilcoxon(diff).pvalue if len(diff) > 5 and diff.abs().sum() > 0 else np.nan
            rows.append(dict(model=m, cond=c, delta_pp=round(diff.mean() * 100, 2), wins=f'{(diff > 0).sum()}/{len(diff)}',
                             p_wilcoxon=round(p, 4) if p == p else p))
    L.append(md(pd.DataFrame(rows), index=False) + '\n' if rows else '(no cross-domain runs yet)\n')
    if (d.kind == 'LODO').any():
        L.append('## Per test source (LODO only, all test images)\n\n' +
                 d[d.kind == 'LODO'].pivot_table(index=['model', 'test_source'], columns='cond', values='macro_f1',
                                                 aggfunc='mean')[CONDS].mul(100).round(1).pipe(md) + '\n')
    (odir / ('report_smoke.md' if a.limit else 'report.md')).write_text('\n'.join(L))
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ['run', 'report']:
        s = sub.add_parser(name)
        s.add_argument('--field-masks', default='v3', choices=list(FIELD_DIRS))
        s.add_argument('--limit', type=int, default=0, help='smoke: this many test images per run')
        if name == 'run':
            s.add_argument('--models', default='DeiT-S,DeiT-S-BG,DeiT-S-BGF')
            s.add_argument('--max-runs', type=int, default=0, help='smoke: first N runs per model')
            s.add_argument('--workers', type=int, default=4)
            s.add_argument('--redo', action='store_true', help='re-test runs already in runs.csv')
    a = p.parse_args()
    {'run': cmd_run, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
