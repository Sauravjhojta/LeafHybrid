"""Issue 1: verification packet for the three mismatched classes, for a plant pathologist or the supervisors.
For each class: the original folder name and image count in each dataset, a grid of random images per dataset (fixed seed),
what the final model predicts instead when that dataset is held out, and specific questions with tick boxes.
Usage: python external/mismatch_packet.py      (then Chrome prints the HTML to PDF, see the last lines)
Output: results/external/mismatch_packet/mismatch_packet.html (+ .pdf)"""
import base64, io, sys, html
from pathlib import Path
import pandas as pd
from PIL import Image
HERE = Path(__file__).resolve().parent.parent
DATA = HERE / 'data'
OUT = HERE / 'results' / 'external' / 'mismatch_packet'
FINAL = 'LeafHybrid-11M-B-LESCROP'
CLASSES = [('Tomato__yellow_leaf_curl_virus', 'Tomato yellow leaf curl virus (TYLCV)'),
           ('Tomato__spider_mites', 'Tomato two-spotted spider mite damage'),
           ('Corn__gray_leaf_spot', 'Corn (maize) gray leaf spot (Cercospora zeae-maydis)')]
SRC = {'plantvillage': 'PlantVillage (lab photos, single detached leaf)', 'plantcity': 'PlantCity (field photos)',
       'plantdoc': 'PlantDoc (web / field photos)'}
LODO = {'plantvillage': 'split_lodo_plantvillage', 'plantcity': 'split_lodo_plantcity', 'plantdoc': 'split_lodo_plantdoc'}
N_IMG = 8


def thumb(p, size=150):
    im = Image.open(DATA / p).convert('RGB'); im.thumbnail((size, size))
    b = io.BytesIO(); im.save(b, 'JPEG', quality=82)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()


def predicted_instead(cls, src):
    """Final model, the dataset held out (three seeds pooled): share of this class's images per predicted class."""
    fs = sorted((HERE / 'results' / FINAL / 'preds').glob(f'{FINAL}__{LODO[src]}__s*.csv'))
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f) for f in fs]); d = d[d.label == cls]
    if not len(d):
        return None
    return (d.pred.value_counts(normalize=True) * 100).head(4), len(d) // len(fs)


def nice(c):
    return c.replace('__', ': ').replace('_', ' ')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(DATA / 'manifest_master.csv', dtype={'md5': str}).drop_duplicates('md5')
    parts = []
    for k, (cls, title) in enumerate(CLASSES, 1):
        s = man[man.label == cls]
        rows = []
        for src in ['plantvillage', 'plantcity', 'plantdoc']:
            g = s[s.source == src]
            if not len(g):
                rows.append(f'<tr><td class="src"><b>{SRC[src]}</b><br><i>not in this dataset</i></td><td></td></tr>'); continue
            orig = ', '.join(f'“{html.escape(o)}”' for o in g.orig_class.unique())
            pick = g.sample(min(N_IMG, len(g)), random_state=0)
            imgs = ''.join(f'<img src="{thumb(p)}">' for p in pick.img_path)
            pi = predicted_instead(cls, src)
            inst = ('' if pi is None else f'<br><span class="pred">When {src} is held out, the model labels these images as: ' +
                    ', '.join(f'{nice(c)} {v:.0f}%' for c, v in pi[0].items()) + '</span>')
            rows.append(f'<tr><td class="src"><b>{SRC[src]}</b><br>folder name {orig}<br>{len(g):,} images{inst}</td>'
                        f'<td class="imgs">{imgs}</td></tr>')
        qs = f'''
<div class="q"><b>Q{k}.1</b> Do the rows above show the <b>same disease</b>?
 <span class="box">☐ yes, all rows</span> <span class="box">☐ only rows: ______</span> <span class="box">☐ no row matches another</span> <span class="box">☐ cannot tell from photos</span></div>
<div class="q"><b>Q{k}.2</b> For each dataset, is the folder label correct for what the photos show? If not, what do they show?<br>
 PlantVillage: ☐ correct ☐ wrong → ____________ &nbsp; PlantCity: ☐ correct ☐ wrong → ____________ &nbsp; PlantDoc: ☐ correct ☐ wrong → ____________</div>
<div class="q"><b>Q{k}.3</b> For training and testing across datasets, these images should be
 <span class="box">☐ kept as one class</span> <span class="box">☐ split into separate classes</span> <span class="box">☐ removed from cross-dataset tests</span> <span class="box">☐ relabelled as: ______</span></div>
<div class="q"><b>Notes</b> (disease stage, symptoms that differ, anything else):<br><div class="lines"></div></div>'''
        parts.append(f'<section><h2>{k}. {title}</h2><table class="grid">{"".join(rows)}</table>{qs}</section>')

    page = f'''<!doctype html><html><head><meta charset="utf-8"><title>Label check: three classes</title><style>
@page {{ size: A4 landscape; margin: 10mm; }}
body {{ font: 10pt/1.35 "DejaVu Sans", Arial, sans-serif; color: #1a1a1a; }}
h1 {{ font-size: 16pt; margin: 0 0 4px; }} h2 {{ font-size: 13pt; color: #1f4d39; margin: 4px 0 6px; }}
section {{ page-break-before: always; }}
table.grid {{ border-collapse: collapse; width: 100%; }} .grid td {{ border: 1px solid #ccc; padding: 4px; vertical-align: top; }}
td.src {{ width: 210px; font-size: 8.5pt; }} td.imgs img {{ height: 92px; margin: 1px; border-radius: 2px; }}
.pred {{ color: #8a2b0f; }} .q {{ margin: 6px 0; }} .box {{ margin-right: 14px; white-space: nowrap; }}
.lines {{ height: 34px; border-bottom: 1px solid #999; }} .intro {{ max-width: 270mm; }}
</style></head><body>
<h1>Request for a label check: three crop-disease classes in three public datasets</h1>
<div class="intro">
<p>We train leaf-disease classifiers on one or two public datasets and test them on a dataset they have not seen (PlantVillage,
PlantCity, PlantDoc; tomato, corn, apple). Across 30 training runs per model, three classes are almost never recognised on an
unseen dataset, for every model we tried (10M to 86M parameters): pooled over all cross-dataset runs, recall is 1–4% for tomato
yellow leaf curl virus, 5–15% for spider mites and 13–22% for corn gray leaf spot, against about 45–95% for most other classes. When we look at the photos, the same class name appears to show different symptoms in different
datasets. Before we report this, we need an independent opinion from someone who knows these diseases.</p>
<p><b>What we ask:</b> for each class (one page each), look at the eight random photos per dataset (chosen by a fixed random seed,
not picked by us) and answer the three questions with a tick. The folder name is the dataset's own label; we merged the three
folders into one class. Please answer from the photos only; "cannot tell" is a useful answer.</p>
<p><b>How the answers will be used:</b> to decide whether these classes are kept, split or removed in the cross-dataset results, and
to state in the paper whether the low scores come from the models or from inconsistent labels. Your name will be mentioned in the
acknowledgements only if you agree.</p>
<p>Checked by: ______________________ &nbsp; Role / expertise: ______________________ &nbsp; Date: __________</p>
</div>
{"".join(parts)}
</body></html>'''
    (OUT / 'mismatch_packet.html').write_text(page, encoding='utf-8')
    print('wrote', OUT / 'mismatch_packet.html')


if __name__ == '__main__':
    main()
