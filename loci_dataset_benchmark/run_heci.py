"""HECI (Xu et al., ICML 2022) on the 13 LOCI benchmarks.

Uses the authors' implementation unchanged
(heci-v20220729/HECI_supplementary_upload/HECI.py, 20 bins).  Two variants,
both as used in the authors' Benchmark.py:
  heci      standardize=False  (their setting for Tuebingen and their own data)
  heci_std  standardize=True   (their setting for AN/LS/MN-U and AN-s/LS-s)

Columns `heci` and `heci_std` hold the margin score(effect->cause) -
score(cause->effect), positive when HECI picks the true direction; this is the
column make_main_table.py and make_benchmark_figures.py read.  The cause is
always passed first, so HECI's strict rule `score_xy < score_yx` would count
every tie as wrong; `*_correct` scores ties 0.5 and the summary counts them.
Pairs on which HECI raises (e.g. too few distinct values to form bins) get a
NaN margin and are reported as failures.  On the current benchmark there are
no ties and no failures.

    python run_heci.py            # run + print summary
    python run_heci.py --summary  # print summary from results/heci.csv
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'heci-v20220729', 'HECI_supplementary_upload'))
import datasets as D                                    # noqa: E402
from HECI import HECI                                   # noqa: E402

OUT = os.path.join(HERE, 'results', 'heci.csv')


def decide(c, e, standardize):
    try:
        _, s_ce, s_ec = HECI(c, e, standardize=standardize)
    except Exception as exc:                             # binning failures
        return np.nan, np.nan, 0.5, type(exc).__name__
    s_ce, s_ec = float(np.ravel(s_ce)[0]), float(np.ravel(s_ec)[0])
    correct = 1.0 if s_ce < s_ec else 0.0 if s_ce > s_ec else 0.5
    return s_ce, s_ec, correct, ''


def score(task):
    bench, pid, c, e, w = task
    row = dict(benchmark=bench, pair_id=pid, n=len(c), weight=w)
    for name, std in (('heci', False), ('heci_std', True)):
        s1, s2, ok, err = decide(c, e, std)
        row.update({name: s2 - s1, f'{name}_fwd': s1, f'{name}_rev': s2,
                    f'{name}_correct': ok, f'{name}_err': err})
    return row


def run(jobs):
    tasks = [(b, pid, c, e, w) for b in [x[0] for x in D.BENCHMARKS]
             for pid, c, e, w in D.load(b)]
    with Pool(jobs) as p:
        rows = p.map(score, tasks, chunksize=4)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    return df


def summary(df):
    gd = pd.read_csv(os.path.join(HERE, 'results', 'per_pair.csv'))
    df = df.merge(gd[['benchmark', 'pair_id', 'unif_correct']],
                  on=['benchmark', 'pair_id'], how='left')
    rows = []
    for b in [x[0] for x in D.BENCHMARKS]:
        s = df[df.benchmark == b]
        r = dict(benchmark=b, pairs=len(s))
        for k in ('heci', 'heci_std'):
            r[k] = s[f'{k}_correct'].mean()
            r[f'{k}_fail'] = int((s[f'{k}_err'].fillna('') != '').sum())
            r[f'{k}_ties'] = int(((s[f'{k}_correct'] == 0.5) &
                                  (s[f'{k}_err'].fillna('') == '')).sum())
        r['gdeci'] = s.unif_correct.mean()
        rows.append(r)
        if b == 'Tuebingen':
            w = s.weight.values
            rows.append(dict(benchmark='Tuebingen (weighted)', pairs=len(s),
                             heci=np.average(s.heci_correct, weights=w),
                             heci_std=np.average(s.heci_std_correct, weights=w),
                             gdeci=np.average(s.unif_correct, weights=w)))
    t = pd.DataFrame(rows)
    syn = t[t.benchmark.isin(D.SYNTHETIC)]
    t = pd.concat([t, pd.DataFrame([dict(
        benchmark='Synthetic macro (12)', pairs=int(syn.pairs.sum()),
        heci=syn.heci.mean(), heci_std=syn.heci_std.mean(), gdeci=syn.gdeci.mean())])])
    pd.set_option('display.width', 160)
    print(t.to_string(index=False, float_format=lambda x: f'{x:.3f}', na_rep=''))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    a = ap.parse_args()
    summary(pd.read_csv(OUT) if a.summary else run(a.jobs))
