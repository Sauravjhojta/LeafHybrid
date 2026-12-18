"""Independent checker for the numbers in the paper. Reads ONLY the raw result files (plain pandas/scipy, no project code),
so it is a second, separate computation of what the paper's table scripts produce.

Usage (from the repository root):   python verify/check_value.py <command> [args]
  models                       list every trained model folder and how many runs it has
  runs MODEL                   every run of a model: split, seed, macro-F1, accuracy, cluster job, finish time
  summary MODEL                Params, In-domain, LODO, Transfer, Cross (= the main-table columns)
  compare A B [lodo|xfer]      paired comparison A minus B as in the paper: per-split means over seeds,
                               mean difference, 95% t-interval, splits A better, t-test p, Wilcoxon p
  plantwild MODEL              PlantWild macro-F1: mean of the nine LODO checkpoints and per held-out dataset
  fieldpv MODEL                Field-PV accuracy / macro-F1 per seed, mean +- SD
  reliability MODEL            ECE cross / in-domain (before / after temperature), error among 50% most confident
  corruption MODEL             LODO macro-F1 clean / mean over corruptions / strongest level / share kept
  lesion [SUFFIX]              Table 'lesion localization' (SUFFIX: '' final model, _abmil, _campool)
  explain [SUFFIX]             Table 'faithfulness, localization, stability'
  repro                        final model: original runs (seeds 42-44) vs complete re-run (seeds 45-47)
  nested A B                   nested rule: A minus B on the transfers between the two datasets other than each held-out one
  phone                        8-bit vs float32 on the nine LODO checkpoints (+ single-pass file if present)
Model names are the folder names under results/ (e.g. LeafHybrid-11M-B-LESCROP = the final model)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

VC = Path(__file__).resolve().parent.parent
RES, EXT = VC / 'results', VC / 'results' / 'external'
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)


def load(m):
    f = RES / m / f'results_{m}.csv'
    if not f.exists():
        sys.exit(f'no results file for {m}: {f}')
    d = pd.read_csv(f)
    d['kind'] = d.split_column.str.extract(r'split_(indomain|lodo|xfer)')[0]
    return d


def models():
    for p in sorted(RES.iterdir()):
        f = p / f'results_{p.name}.csv'
        if f.exists():
            print(f'{p.name:40s} {len(pd.read_csv(f)):3d} runs')


def runs(m):
    d = load(m)
    print(d[['split_column', 'seed', 'test_macro_f1', 'test_acc', 'n_test', 'params_M', 'pbs_job', 'finished_at']]
          .assign(test_macro_f1=lambda x: (x.test_macro_f1 * 100).round(2), test_acc=lambda x: (x.test_acc * 100).round(2))
          .sort_values(['split_column', 'seed']).to_string(index=False))


def summary(m):
    d = load(m); g = d.groupby('kind').test_macro_f1.mean() * 100; x = d[d.kind != 'indomain']
    print(f'{m}: {len(d)} runs, params {d.params_M.iloc[0]:.2f}M | in-domain {g.get("indomain", np.nan):.1f} | '
          f'LODO {g.get("lodo", np.nan):.1f} | transfer {g.get("xfer", np.nan):.1f} | cross {x.test_macro_f1.mean() * 100:.1f} ({len(x)} runs)')


def compare(a, b, kinds=('lodo', 'xfer')):
    A, B = load(a), load(b); k = ['split_column', 'seed']
    m = A[A.kind.isin(kinds)][k + ['test_macro_f1']].merge(B[k + ['test_macro_f1']], on=k, suffixes=('_a', '_b'))
    m['d'] = (m.test_macro_f1_a - m.test_macro_f1_b) * 100
    s = m.groupby('split_column').d.mean()
    print(s.round(2).to_string()); n = len(s); mu = s.mean(); se = s.std(ddof=1) / np.sqrt(n); h = stats.t.ppf(0.975, n - 1) * se
    pw = stats.wilcoxon(s.values).pvalue if n >= 5 else np.nan
    print(f'\n{a} minus {b}: mean {mu:+.2f} points, 95% interval [{mu - h:+.1f}, {mu + h:+.1f}], better in {(s > 0).sum()}/{n} splits, '
          f't-test p = {stats.ttest_1samp(s.values, 0).pvalue:.2g}, Wilcoxon p = {pw:.2g}  ({len(m)} paired runs)')


def plantwild(m):
    fs = [f for f in sorted(EXT.glob('plantwild*.csv')) if 'images' not in f.name and 'backup' not in f.name]
    hit = [(f, pd.read_csv(f)) for f in fs]; hit = [(f, d[d.model == m]) for f, d in hit if 'model' in d and (d.model == m).any()]
    if not hit:
        sys.exit(f'{m} not found in any PlantWild file')
    f, d = hit[-1]
    print(f'file {f.name}: {len(d)} checkpoints')
    print((d.groupby('split').macro_f1.mean() * (100 if d.macro_f1.max() <= 1 else 1)).round(1).to_string())
    print(f'mean of all checkpoints: {d.macro_f1.mean() * (100 if d.macro_f1.max() <= 1 else 1):.1f}')


def fieldpv(m):
    d = pd.read_csv(VC / 'results_fieldpv' / m / f'results_{m}.csv')
    print(d[['seed', 'test_acc', 'test_macro_f1']].assign(test_acc=d.test_acc * 100, test_macro_f1=d.test_macro_f1 * 100).round(2).to_string(index=False))
    print(f'accuracy {d.test_acc.mean() * 100:.1f} +- {d.test_acc.std(ddof=1) * 100:.1f}, macro-F1 {d.test_macro_f1.mean() * 100:.1f}')


def reliability(m):
    d = pd.concat([pd.read_csv(EXT / f) for f in ('final_reliability.csv', 'final_reliability_large.csv') if (EXT / f).exists()])
    d = d[d.model == m]
    for k, g in d.groupby(d.kind == 'indomain'):
        print(('in-domain' if k else 'cross-dataset') + f': ECE {g.ece.mean():.3f} -> after temperature {g.ece_cal.mean():.3f}, '
              f'error among 50% most confident {g.risk50.mean() * (100 if g.risk50.max() <= 1 else 1):.0f}%  ({len(g)} runs)')


def corruption(m):
    d = pd.concat([pd.read_csv(EXT / f) for f in ('corruption.csv', 'corruption_large.csv') if (EXT / f).exists()])
    d = d[(d.model == m) & (d.kind == 'lodo')]
    f = d.macro_f1 * (100 if d.macro_f1.max() <= 1 else 1); d = d.assign(f=f)
    clean = d[d.corruption == 'clean'].f.mean(); cor = d[d.corruption != 'clean']
    strong = cor[cor.severity == cor.severity.max()].f.mean()
    print(f'clean {clean:.1f} | mean corrupted {cor.f.mean():.1f} | strongest {strong:.1f} | kept {cor.f.mean() / clean * 100:.0f}%')


def lesion(sfx=''):
    d = pd.read_csv(EXT / f'lesion_localization{sfx}.csv'); h = d[d.masks == 'hand']
    print(h.groupby('map').agg(photos=('md5', 'nunique'), mass_on_lesions=('on_lesion', 'mean'), lift_median=('lift', 'median'),
                               max_on_lesion_pct=('hit', lambda x: x.mean() * 100)).round(2).to_string())


def explain(sfx=''):
    f = pd.read_csv(EXT / f'explain_faith{sfx}.csv'); l = pd.read_csv(EXT / f'explain_loc{sfx}.csv'); s = pd.read_csv(EXT / f'explain_stab{sfx}.csv')
    t = f.groupby(['model', 'map'])[['del_auc', 'ins_auc']].mean().join(
        l.groupby(['model', 'map'])[['ap', 'iou_10', 'prec_10', 'rec_10']].mean()).join(s.groupby(['model', 'map']).spearman.mean())
    print(t.round(3).to_string()); print(f'photos: faithfulness {f.md5.nunique()}, painted {l.md5.nunique()}')


def phone():
    for fn in ('w8_eval.csv', 'w8_eval_notta.csv'):
        if (EXT / fn).exists():
            d = pd.read_csv(EXT / fn)
            print(f'{fn}: float32 {d.f1_fp32.mean():.2f}, 8-bit weights {d.f1_w8.mean():.2f}, agreement {d.agreement.mean():.1f}%, '
                  f'max |diff| {(d.f1_w8 - d.f1_fp32).abs().max():.2f}, size {d.size_fp32_MB.iloc[0]:.1f} -> {d.size_w8_MB.iloc[0]:.1f} MB ({len(d)} checkpoints)')
    t = EXT / 'phone_latency.txt'
    if t.exists():
        print(t.read_text())


def repro():
    m = 'LeafHybrid-11M-B-LESCROP'
    o = load(m); r = pd.read_csv(VC / 'results_repro' / m / f'results_{m}.csv')
    r['kind'] = r.split_column.str.extract(r'split_(indomain|lodo|xfer)')[0]
    for n, d in (('original', o), ('reproduction', r)):
        g = d.groupby('kind').test_macro_f1.mean() * 100; x = d[d.kind != 'indomain']
        print(f'{n:12s} seeds {sorted(int(s) for s in d.seed.unique())}: in-domain {g.get("indomain", np.nan):.1f} LODO {g.get("lodo", np.nan):.1f} '
              f'transfer {g.get("xfer", np.nan):.1f} cross {x.test_macro_f1.mean() * 100:.1f} ({len(d)} runs)')


def nested(a, b):
    A, B = load(a), load(b); k = ['split_column', 'seed']; ds = ['plantvillage', 'plantcity', 'plantdoc']
    for t in ds:
        o = [d for d in ds if d != t]; sp = [f'split_xfer_{o[0]}_to_{o[1]}', f'split_xfer_{o[1]}_to_{o[0]}']
        m = A[A.split_column.isin(sp)][k + ['test_macro_f1']].merge(B[k + ['test_macro_f1']], on=k)
        d = ((m.test_macro_f1_x - m.test_macro_f1_y) * 100).mean()
        print(f'held out {t:12s}: {d:+.2f} on {len(m)} transfer runs -> {"keep" if d > 0 else "reject"}')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    c, a = sys.argv[1], sys.argv[2:]
    {'models': models, 'runs': runs, 'summary': summary, 'plantwild': plantwild, 'fieldpv': fieldpv, 'reliability': reliability,
     'corruption': corruption, 'lesion': lesion, 'explain': explain, 'phone': phone, 'repro': repro, 'nested': nested,
     'compare': lambda *x: compare(x[0], x[1], (x[2],) if len(x) > 2 else ('lodo', 'xfer'))}[c](*a)
