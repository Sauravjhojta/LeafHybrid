"""Every run of every experiment vs the cluster's own job logs (2026-12-16). For each row of results/<model>/results_<model>.csv,
find the log block '===== MODEL | SPLIT | seed N | ...' and its 'TEST ... macro-F1=x' line in the PBS logs (*.o<jobid>), and
compare x with test_macro_f1 (4 decimals, as printed in the log). Output: results/provenance/logs_vs_results.csv + summary."""
import re
from collections import defaultdict
from pathlib import Path
import pandas as pd
VC = Path(__file__).resolve().parent.parent
logs = defaultdict(list)          # (model, split, seed) -> [(macro_f1, logfile, jobid)]
hdr = re.compile(r'^===== (\S+) \| (\S+) \| seed (\d+) \|'); tst = re.compile(r'^TEST .*macro-F1=([0-9.]+)')
for f in list(VC.glob('*.o*')) + list((VC / 'results_backup').rglob('*.o[0-9]*')):
    cur = None
    for line in f.read_text(errors='replace').splitlines():
        m = hdr.match(line)
        if m:
            cur = (m.group(1), m.group(2), int(m.group(3))); continue
        t = tst.match(line)
        if t and cur:
            logs[cur].append((float(t.group(1)), f.name, f.name.split('.o')[-1]))
rows = []
for p in sorted((VC / 'results').iterdir()):
    rf = p / f'results_{p.name}.csv'
    if not rf.exists():
        continue
    d = pd.read_csv(rf)
    for r in d.itertuples():
        hits = logs.get((r.model, r.split_column, int(r.seed)), [])
        v = round(r.test_macro_f1, 4)
        ok = [h for h in hits if abs(h[0] - v) < 0.00006]
        job = str(r.pbs_job).split('.')[0]
        rows.append(dict(model=r.model, split=r.split_column, seed=r.seed, results_f1=v, n_log_entries=len(hits),
                         match=bool(ok), log_file=(ok or hits or [(None, '', '')])[0][1],
                         log_values=';'.join(f'{h[0]:.4f}' for h in hits), job_in_results=job,
                         job_log_exists=any(VC.glob(f'*.o{job}'))))
o = pd.DataFrame(rows); o.to_csv(VC / 'results' / 'provenance' / 'logs_vs_results.csv', index=False)
print(f'{len(o)} runs in {o.model.nunique()} experiments | matched in a log: {o.match.sum()} | in a log but value differs: '
      f'{((o.n_log_entries > 0) & ~o.match).sum()} | no log entry: {(o.n_log_entries == 0).sum()} | job log file exists: {o.job_log_exists.sum()}')
bad = o[~o.match]
if len(bad):
    print(bad.groupby('model').agg(runs=('split', 'size'), with_log=('n_log_entries', lambda x: (x > 0).sum()),
                                   job_log=('job_log_exists', 'sum')).to_string())
