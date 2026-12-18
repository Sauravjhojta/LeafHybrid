"""Sample a checking set of images and build a self-contained labelling page (mask_gt/labeller.html).

Usage:  python mask_gt/build_label_set.py
Output: mask_gt/label_set.csv (the sampled images) and mask_gt/labeller.html (open it in any browser, offline).
        Draw the leaf masks, press "Export" and copy the JSON back to mask_gt/labels.json, then run score_masks.py.

Sampling is random within each (source, class), not by whether a mask was found, so the scores are fair estimates of
how good the masks are for that class. Weak classes (low DSAL acceptance) get extra images. PlantVillage images come
from the 600 that also have DSAL masks, so the lab rule and DSAL can be compared on the same images.
"""
import base64, io, json
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / 'data'
SIZE = 448                                     # long side of images in the page; masks are scored at this size
PER_CLASS = {'plantcity': 5, 'plantdoc': 6, 'plantvillage': 3}
EXTRA = 4                                      # extra images for each weak class below
WEAK = [('plantcity', 'Corn__healthy'), ('plantcity', 'Corn__fungal_leaf'), ('plantcity', 'Corn__gray_leaf_spot'),
        ('plantdoc', 'Tomato__yellow_leaf_curl_virus'), ('plantdoc', 'Apple__healthy'), ('plantdoc', 'Tomato__healthy'),
        ('plantdoc', 'Corn__common_rust'), ('plantvillage', 'Corn__healthy')]


def main():
    man = pd.read_csv(DATA / 'manifest_master.csv', dtype={'md5': str}).drop_duplicates('md5')[['img_path', 'md5', 'source', 'label']]
    dsal = pd.read_csv(DATA / 'masks_dsal' / 'index.csv', dtype={'md5': str}).drop_duplicates('md5', keep='last')
    pool = pd.concat([man[man.source != 'plantvillage'],
                      man[(man.source == 'plantvillage') & man.md5.isin(set(dsal.md5))]])
    rng = np.random.default_rng(0)
    picks = []
    for (s, c), g in pool.groupby(['source', 'label']):
        n = PER_CLASS[s] + (EXTRA if (s, c) in WEAK else 0)
        picks.append(g.sample(min(n, len(g)), random_state=int(rng.integers(1e9))))
    s = pd.concat(picks).sample(frac=1, random_state=0).reset_index(drop=True)   # shuffled: no class runs while labelling
    s.to_csv(HERE / 'label_set.csv', index=False)

    items = []
    for r in s.itertuples():
        im = Image.open(DATA / r.img_path).convert('RGB')
        im.thumbnail((SIZE, SIZE), Image.BILINEAR)
        buf = io.BytesIO(); im.save(buf, 'JPEG', quality=85)
        items.append(dict(md5=r.md5, source=r.source, label=r.label, w=im.width, h=im.height,
                          src='data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()))
    html = (HERE / 'labeller_template.html').read_text().replace('/*__ITEMS__*/[]', json.dumps(items))
    (HERE / 'labeller.html').write_text(html)
    print(s.groupby('source').size().to_string())
    print(f'{len(s)} images -> {HERE / "labeller.html"} ({(HERE / "labeller.html").stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
