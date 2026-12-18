#!/usr/bin/env python
"""Re-decide test vs excluded for the cross-dataset splits (LODO + transfer) in data/manifest_master.csv.

Old rule (notebook 00): a test image was excluded when it shared a near-duplicate *group* with any training image.
Groups are connected components of same-label pairs with dHash <= 6, and chaining made some huge (518 PlantVillage
TYLCV images, 449 corn common rust). One PlantDoc image in such a group removed the whole group from the PV test set,
even though most members were 8-14 bits away from every training image.

New rule: a test image is excluded only when it directly matches a training-source image:
  * its class is not in the training data (unchanged), or
  * exact duplicate (same md5), or
  * any label, dHash <= 4 (same photo, possibly relabelled), or
  * same label, dHash <= 6 (re-encoded / resized copy).
Only hashes with 8-56 set bits are matched (near-uniform images give meaningless hashes), as in notebook 00.

Train and val rows are not touched, so every trained checkpoint stays valid (the train_key fingerprint is unchanged).
In-domain split columns are not touched.

    python fix_test_exclusion.py            # dry run: prints the changes
    python fix_test_exclusion.py --write    # writes manifest_master.csv, folds.json and fold_exclusions.csv
"""
import argparse, hashlib, json, os
from pathlib import Path

import numpy as np
import pandas as pd

NEAR_DUP_HAMMING = 4
SAME_LABEL_HAMMING = 6
POP = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)


def to_u64(hexes):
    return np.array([int(h, 16) for h in hexes], dtype=np.uint64)


def informative(h):
    bits = POP[h.view(np.uint8)].reshape(-1, 8).sum(1)
    return (bits >= 8) & (bits <= 56)


def min_hamming(q, ref, chunk=256):
    out = np.full(len(q), 64, dtype=np.int32)
    if len(ref):
        for i in range(0, len(q), chunk):
            x = q[i:i + chunk, None] ^ ref[None, :]
            out[i:i + chunk] = POP[x.view(np.uint8)].reshape(x.shape[0], len(ref), 8).sum(-1).min(1)
    return out


def train_key(man, col):
    # same fingerprint as vit_baselines.py
    s = man[col]
    return hashlib.md5((','.join(sorted(man.md5[s == 'train'])) + '|' + ','.join(sorted(man.md5[s == 'val']))).encode()).hexdigest()


def atomic_write(path, write):
    tmp = path.with_name(path.name + '.tmp')
    write(tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=str(Path(__file__).resolve().parent / 'data'))
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    data = Path(a.data_dir)

    man = pd.read_csv(data / 'manifest_master.csv', dtype={'md5': str, 'dhash': str}, low_memory=False)
    folds = json.load(open(data / 'folds.json'))
    H = to_u64(man.dhash.str.zfill(16))
    inf = informative(H)
    cols = [c for c in folds if c.startswith(('split_lodo_', 'split_xfer_'))]
    keys_before = {c: train_key(man, c) for c in cols}

    log, summary = [], []
    for col in cols:
        info = folds[col]
        s = man[col].copy()
        tr = man.source.isin(info['train_sources']).values
        te = (man.source == info['test_source']).values
        assert s[tr].isin(['train', 'val']).all(), f'{col}: training-source rows that are not train/val'
        train_classes = set(man.label[s == 'train'])
        unseen = te & ~man.label.isin(train_classes).values

        exact = te & man.md5.isin(set(man.md5[tr])).values
        near_any = np.zeros(len(man), bool)
        q = np.where(te & inf)[0]
        near_any[q] = min_hamming(H[q], H[tr & inf]) <= NEAR_DUP_HAMMING
        near_same = np.zeros(len(man), bool)
        for lab in man.label[te].unique():
            q = np.where(te & inf & (man.label == lab).values)[0]
            ref = tr & inf & (man.label == lab).values
            if len(q) and ref.any():
                near_same[q] = min_hamming(H[q], H[ref]) <= SAME_LABEL_HAMMING

        reasons = [('class not in training data', unseen),
                   ('exact duplicate of a train/val image', exact & ~unseen),
                   (f'near duplicate of a train/val image (any label, dHash<={NEAR_DUP_HAMMING})', near_any & ~exact & ~unseen),
                   (f'same-label near duplicate of a train/val image (dHash<={SAME_LABEL_HAMMING})', near_same & ~near_any & ~exact & ~unseen)]
        excl = np.zeros(len(man), bool)
        for reason, mask in reasons:
            excl |= mask
            for r in man[mask].itertuples():
                log.append({'split_column': col, 'reason': reason, 'source': r.source, 'label': r.label, 'md5': r.md5, 'orig_path': r.orig_path})

        new = s.copy()
        new[te] = np.where(excl[te], 'excluded', 'test')
        old_test, new_test = int((s == 'test').sum()), int((new == 'test').sum())
        back = int(((s == 'excluded') & (new == 'test')).sum())
        out_ = int(((s == 'test') & (new == 'excluded')).sum())
        summary.append({'split_column': col, 'test_before': old_test, 'test_after': new_test,
                        'returned_to_test': back, 'newly_excluded': out_,
                        'excluded_leakage_after': int((excl & ~unseen).sum())})
        man[col] = new

        n_src = int(te.sum())
        present = sorted(man.label[new == 'test'].unique())
        info.update({'n_test': new_test, 'test_classes_present': present,
                     'coverage': f'{len(present)}/{info["test_source_classes_total"]}',
                     'test_images_usable': f'{new_test}/{n_src}',
                     'test_exclusion_rule': f'direct: exact md5, any-label dHash<={NEAR_DUP_HAMMING}, '
                                            f'same-label dHash<={SAME_LABEL_HAMMING}, unseen class'})

    # the whole point: training data must be identical, so the trained checkpoints stay valid
    for c in cols:
        assert train_key(man, c) == keys_before[c], f'{c}: train/val changed'

    summ = pd.DataFrame(summary).set_index('split_column')
    print(summ.to_string())
    excl_df = pd.DataFrame(log, columns=['split_column', 'reason', 'source', 'label', 'md5', 'orig_path'])
    print('\nexcluded images by reason:\n' + excl_df.groupby(['split_column', 'reason']).size().to_string())
    per_class = pd.concat({c: man[man[c] == 'test'].label.value_counts() for c in cols}, axis=1).fillna(0).astype(int)
    if not a.write:
        print('\ndry run: nothing written (use --write)')
        return
    atomic_write(data / 'manifest_master.csv', lambda p: man.to_csv(p, index=False))
    atomic_write(data / 'folds.json', lambda p: json.dump(folds, open(p, 'w'), indent=1))
    excl_df.to_csv(data / 'fold_exclusions.csv', index=False)
    per_class.to_csv(data / 'test_counts_per_class.csv')
    summ.to_csv(data / 'test_exclusion_change.csv')
    print(f'\nwritten: {data / "manifest_master.csv"}, folds.json, fold_exclusions.csv, test_counts_per_class.csv, test_exclusion_change.csv')


if __name__ == '__main__':
    main()
