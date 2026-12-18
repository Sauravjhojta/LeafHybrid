"""Do features of an unseen dataset overlap with the training datasets? (analysis after Guo et al. 2025, Fig. 5)
For leave-one-dataset-out checkpoints, the pooled feature in front of the classifier is extracted for the same images
of the two training datasets (their validation rows) and of the held-out dataset, classes shared by all three.
Outputs: report_figs/fig6_feature_overlap.png (t-SNE) and results/external/feature_overlap.csv with
  domain accuracy   5-fold accuracy of a linear classifier "training datasets vs held-out dataset" (50 % = aligned)
  proxy A-distance  2 * (1 - 2 * error) of that classifier (0 = aligned, 2 = fully separable)
  class kNN         accuracy of a 5-NN class vote for held-out images among training-dataset features
Usage: python external/feature_overlap.py [split] [seed] [MODEL,...]      (CPU is enough)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import vit_baselines as vb
from PIL import Image
import torchvision.transforms as T

SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'split_lodo_plantdoc'
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
MODELS = (sys.argv[3].split(',') if len(sys.argv) > 3 else ['TinyViT-11M', 'TinyViT-11M-BGF-V3', 'LeafHybrid-11M'])
NAMES = {'TinyViT-11M': 'plain backbone', 'TinyViT-11M-BGF-V3': 'backbone + recipe', 'LeafHybrid-11M': 'LeafHybrid (ours)',
         'DeiT-S': 'DeiT-S plain', 'DeiT-S-BGF-V3': 'DeiT-S + recipe', 'DINOv2-ViT-B14': 'DINOv2-B plain'}
PER = 25      # images per (dataset, class)


def sample(man):
    s = man[SPLIT]
    held = man.source[s == 'test'].mode()[0]
    shared = sorted(set.intersection(*[set(man.label[man.source == d]) for d in vb.SOURCES]))
    rows = []
    for d in vb.SOURCES:
        part = man[(man.source == d) & (s == ('test' if d == held else 'val')) & man.label.isin(shared)]
        rows += [g.sample(min(PER, len(g)), random_state=0) for _, g in part.groupby('label')]
    out = pd.concat(rows).reset_index(drop=True)
    return out, held, shared


def features(tag, rows, data):
    ck = HERE / 'results' / tag / 'checkpoints' / f'{tag}__{SPLIT}__s{SEED}.pt'
    c = torch.load(ck, map_location='cpu', weights_only=False)
    vb.set_model(tag)
    if vb.RECIPE.get('species'):
        vb.set_species(c['classes'])
    model = vb.build_model(len(c['classes']), pretrained=False)[0]
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c['state_dict'].items()})
    model.eval()
    fc = vb.head_modules(model)[0]                         # the class layer: its input is the pooled feature
    grab = []
    h = fc.register_forward_pre_hook(lambda m, a: grab.append(a[0].detach().flatten(1)))
    tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(c['mean'], c['std'])])
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            model(torch.stack([tf(Image.open(data / p).convert('RGB')) for p in rows.img_path[i:i + 32]]))
    h.remove()
    return torch.cat(grab).numpy()


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.manifold import TSNE
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    vb.import_torch()
    data = HERE / 'data'
    man = vb.read_manifest(data)
    rows, held, shared = sample(man)
    print(f'{SPLIT} seed {SEED}: held-out {held}; {len(shared)} shared classes; images per dataset {rows.source.value_counts().to_dict()}', flush=True)
    dom = (rows.source == held).values.astype(int)
    col = {'plantvillage': '#1f77b4', 'plantcity': '#2ca02c', 'plantdoc': '#d62728'}
    fig, axes = plt.subplots(1, len(MODELS), figsize=(5.2 * len(MODELS), 5))
    res = []
    for ax, tag in zip(np.atleast_1d(axes), MODELS):
        F = StandardScaler().fit_transform(features(tag, rows, data))
        acc = cross_val_score(LogisticRegression(max_iter=2000, C=0.1, class_weight='balanced'), F, dom,
                              cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring='balanced_accuracy').mean()
        knn = KNeighborsClassifier(5).fit(F[dom == 0], rows.label[dom == 0])
        kacc = (knn.predict(F[dom == 1]) == rows.label[dom == 1].values).mean()
        res.append(dict(model=tag, split=SPLIT, seed=SEED, held_out=held, n=len(rows), domain_acc=acc * 100,
                        proxy_a_distance=2 * (1 - 2 * (1 - acc)), class_knn_acc=kacc * 100))
        print(f'{tag:24s} domain accuracy {acc * 100:5.1f} %   proxy A-distance {res[-1]["proxy_a_distance"]:.2f}   '
              f'held-out class 5-NN accuracy {kacc * 100:5.1f} %', flush=True)
        Z = TSNE(2, perplexity=30, init='pca', random_state=0).fit_transform(F)
        for d in vb.SOURCES:
            m = (rows.source == d).values
            ax.scatter(Z[m, 0], Z[m, 1], s=9, alpha=0.65, c=col[d], marker='x' if d == held else 'o',
                       label=f'{d}{" (held out)" if d == held else ""}')
        ax.set_title(f'{NAMES.get(tag, tag)}\ndomain accuracy {acc * 100:.0f} %, held-out 5-NN {kacc * 100:.0f} %', fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    np.atleast_1d(axes)[0].legend(fontsize=9, loc='best')
    fig.suptitle(f'Features of the held-out dataset vs the training datasets ({SPLIT.replace("split_", "")}, seed {SEED}, '
                 f'{len(shared)} shared classes)', fontsize=12)
    fig.tight_layout()
    out = HERE / 'report_figs' / f'fig6_feature_overlap__{SPLIT.replace("split_", "")}.png'
    fig.savefig(out, dpi=130)
    f = HERE / 'results' / 'external' / 'feature_overlap.csv'
    df = pd.DataFrame(res)
    if f.exists():
        df = pd.concat([pd.read_csv(f), df]).drop_duplicates(['model', 'split', 'seed'], keep='last')
    df.to_csv(f, index=False)
    print('wrote', out, 'and', f)


if __name__ == '__main__':
    main()
