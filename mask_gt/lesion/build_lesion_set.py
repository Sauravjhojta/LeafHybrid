"""Issue 3: hand-labelled lesion set for testing whether lesion pooling looks at symptoms.

Samples diseased test images (no 'healthy' classes) from the held-out dataset of each leave-one-dataset-out split, stratified by
(source, class), and builds a self-contained page to paint the lesions with a brush (mask_gt/lesion/lesion_labeller.html,
opens offline in any browser). Paint every visible symptom (spots, blight, mould, rust pustules, mosaic / yellowing patches,
mite stippling); press Export and save the file as mask_gt/lesion/lesion_labels.json, then run
external/lesion_localization.py.
Usage: python mask_gt/lesion/build_lesion_set.py
Output: mask_gt/lesion/lesion_label_set.csv, mask_gt/lesion/lesion_labeller.html"""
import base64, io, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import vit_baselines as vb
DATA = ROOT / 'data'
SIZE = 448
PER_CLASS = {'plantdoc': 6, 'plantcity': 4, 'plantvillage': 3}
LODO = {'plantdoc': 'split_lodo_plantdoc', 'plantcity': 'split_lodo_plantcity', 'plantvillage': 'split_lodo_plantvillage'}


def main():
    man = vb.read_manifest(DATA); folds = vb.read_folds(DATA, man)
    picks = []
    rng = np.random.default_rng(7)
    for src, col in LODO.items():
        te = vb.test_rows(man, folds, col)
        te = te[(te.source == src) & ~te.label.str.endswith('healthy')].drop_duplicates('md5')
        for c, g in te.groupby('label'):
            picks.append(g.sample(min(PER_CLASS[src], len(g)), random_state=int(rng.integers(1e9))).assign(split=col))
    s = pd.concat(picks).sample(frac=1, random_state=0).reset_index(drop=True)[['img_path', 'md5', 'source', 'label', 'split']]
    s.to_csv(HERE / 'lesion_label_set.csv', index=False)
    items = []
    for r in s.itertuples():
        im = Image.open(DATA / r.img_path).convert('RGB')
        im.thumbnail((SIZE, SIZE), Image.BILINEAR)
        buf = io.BytesIO(); im.save(buf, 'JPEG', quality=88)
        items.append(dict(md5=r.md5, source=r.source, label=r.label, w=im.width, h=im.height,
                          src='data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()))
    html = (HERE / 'lesion_labeller_template.html').read_text().replace('/*__ITEMS__*/[]', json.dumps(items))
    (HERE / 'lesion_labeller.html').write_text(html)
    print(s.groupby('source').size().to_string())
    print(f'{len(s)} images -> {HERE / "lesion_labeller.html"} ({(HERE / "lesion_labeller.html").stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
