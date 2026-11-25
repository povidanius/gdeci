"""The two RECI variants on rank-transformed data, as GDECI sees it.

Both RECI columns of Table (b) min-max scale each variable inside
`b_fit_score`, and min-max scaling is invariant to every increasing affine map:
raw, standardized and min-max inputs give identical numbers.  The rank
transform T_unif is monotone but *not* affine, so it is the one preprocessing
that genuinely changes what RECI computes -- and it is the preprocessing GDECI
is reported under.  This script runs both RECI variants on exactly that input,
so the comparison in Table (b) is like for like:

    RECI^unif        cdt.causality.pairwise.RECI(degree=3) as shipped
                     (an intercept plus a pure cubic, the MON class; see
                     run_reci.py) on the ranks
    RECI^unif_poly   the paper's POLY class with the per-pair cross-validated
                     degree of run_reci_poly.py, on the ranks

Nothing about either method changes here: the classes, the decision rule
`b_fit_score(b, a) - b_fit_score(a, b)` and the sign convention are imported
from `run_reci.py` and `run_reci_poly.py` unchanged.  Only the input differs.

Why this is worth a column.  After the rank transform both variables carry the
same grid {1..n}/(n+1), so they have identical marginal variances.
`run_reci_poly.py --diagnose` shows that the shipped RECI's score collapses onto
a difference of min-max marginal variances, which is what drops it below chance
on suites every other method solves; under T_unif that difference is exactly
zero by construction and the score has to come from the regression fits alone.

Ties.  The rank transform needs a tie rule, and the reported GDECI column does
not fix one: it breaks ties at random and averages the decision over the ten
seeds of `TIE_SEEDS`.  The same protocol is used here, through the same
`lap_nlogn.rank_grid`, the same generator and the same draw order as
`run_benchmark.unif_over_seeds`, so for every pair and seed these columns see
the *identical* rank vectors GDECI saw.  Pairs without ties need one evaluation.
Per-pair correctness is therefore a fraction in [0, 1], exactly like the
`unif_correct` column of `per_pair.csv`, and the table averages it the same way.

    python run_reci_rank.py                 all 1899 pairs -> results/reci_rank.csv
    python run_reci_rank.py --jobs 4        parallel over pairs
    python run_reci_rank.py --limit 20      first 20 pairs per benchmark, for a smoke test
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import datasets as D
from lap_nlogn import rank_grid
# The two methods, imported rather than restated.  Both modules force the
# `gelsy` LAPACK driver at import, which is required for the sklearn path they
# use; see the LAPACK note in run_reci.py.
from run_reci import RECI, closed_form_mse
from run_reci_poly import RECIPoly, rescale, select_degree

# The same tie-breaking seeds as run_benchmark.py and run_nlogn.sh.
TIE_SEEDS = tuple(range(10))


def has_ties(v):
    return len(np.unique(v)) < len(v)


def score_pair(task):
    """Per-seed means for one pair: (scores, correctness, modal degree).

    The shipped cubic is checked against its closed form on every seed, as in
    run_reci.py; `worst` is the largest deviation seen.
    """
    name, pid, cause, effect, weight = task
    cause = np.asarray(cause, float)
    effect = np.asarray(effect, float)
    ties = has_ties(cause) or has_ties(effect)
    seeds = TIE_SEEDS if ties else TIE_SEEDS[:1]

    cubic = RECI(degree=3)
    cub_s, cub_ok, poly_s, poly_ok, degrees, worst = [], [], [], [], [], 0.0
    cf_s, cf_ok, flips = [], [], 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        xr = rank_grid(cause, rng)
        yr = rank_grid(effect, rng)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            s = float(cubic.predict_proba((xr, yr)))
        ref = closed_form_mse(yr, xr) - closed_form_mse(xr, yr)
        worst = max(worst, abs(s - ref))
        flips += int((s > 0) != (ref > 0))
        cub_s.append(s)
        cub_ok.append(float(s > 0))
        cf_s.append(ref)
        cf_ok.append(float(ref > 0))

        # The degree is selected explicitly rather than through RECIPoly's
        # per-pair cache: that cache keys on (len, sum, sum of squares), which
        # every rank vector of a given length shares, so on ranks it would
        # collide across seeds and across pairs.
        degree = select_degree(rescale(xr), rescale(yr))
        p = float(RECIPoly(degree=degree).predict_proba((xr, yr)))
        poly_s.append(p)
        poly_ok.append(float(p > 0))
        degrees.append(degree)

    return dict(benchmark=name, pair_id=pid, n=len(cause), weight=weight,
                ties=bool(ties), seeds=len(seeds),
                reci_rank=float(np.mean(cub_s)),
                reci_rank_correct=float(np.mean(cub_ok)),
                reci_rank_closed=float(np.mean(cf_s)),
                reci_rank_closed_correct=float(np.mean(cf_ok)),
                abs_score=float(np.mean(np.abs(cub_s))),
                sign_flips=flips,
                reci_poly_rank=float(np.mean(poly_s)),
                reci_poly_rank_correct=float(np.mean(poly_ok)),
                degree=int(np.bincount(degrees).argmax()),
                worst_closed_form_gap=worst)


def tasks(limit):
    for name, _, _, _ in D.BENCHMARKS:
        pairs = list(D.load(name))
        for pid, cause, effect, weight in (pairs[:limit] if limit else pairs):
            yield (name, pid, cause, effect, weight)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0,
                    help='only the first N pairs of each benchmark (smoke test)')
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'reci_rank.csv'))
    args = ap.parse_args()

    work = list(tasks(args.limit))
    print(f'scoring {len(work)} pairs, {len(TIE_SEEDS)} tie seeds where ties occur '
          f'(jobs={args.jobs})', flush=True)
    t0 = time.time()
    rows = []
    if args.jobs > 1:
        from multiprocessing import Pool
        with Pool(args.jobs) as pool:
            for k, r in enumerate(pool.imap_unordered(score_pair, work, 8), 1):
                rows.append(r)
                if k % 200 == 0 or k == len(work):
                    print(f'  {k}/{len(work)} ({time.time() - t0:.0f}s)', flush=True)
    else:
        for k, t in enumerate(work, 1):
            rows.append(score_pair(t))
            if k % 200 == 0 or k == len(work):
                print(f'  {k}/{len(work)} ({time.time() - t0:.0f}s)', flush=True)

    order = {b[0]: i for i, b in enumerate(D.BENCHMARKS)}
    df = pd.DataFrame(rows).sort_values(
        ['benchmark', 'pair_id'], key=lambda s: s.map(order) if s.name == 'benchmark' else s
    ).reset_index(drop=True)
    worst = float(df.pop('worst_closed_form_gap').max())
    flips = int(df.pop('sign_flips').sum())
    total_evals = int(df.seeds.sum())
    typical = float(df.pop('abs_score').median())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    print('wrote', args.out, df.shape)
    print(f'max |CDT cubic score - closed form| over every pair and seed: {worst:.2e}')
    print(f'median |CDT cubic score| over the same evaluations: {typical:.2e}')
    print(f'sign disagreements between the CDT solve and its closed form: '
          f'{flips} of {total_evals} pair-seed evaluations '
          f'({100.0 * flips / total_evals:.1f}%)')
    if typical < 10 * worst:
        print('  NOTE: the cubic score on ranks is of the same order as the solve '
              'error, i.e. the decision is numerically indeterminate; compare the '
              'reci_rank_closed_correct column, which uses the exact closed form.')
    print(f'pairs with ties: {int(df.ties.sum())} of {len(df)} '
          f'(averaged over {len(TIE_SEEDS)} seeds each)')

    print('\naccuracy by benchmark (fraction of tie seeds scored correct):')
    print(f'  {"benchmark":10s} {"RECI^unif":>10s} {"(closed form)":>14s} '
          f'{"RECI^unif_poly":>15s}')
    for name, _, _, _ in D.BENCHMARKS:
        d = df[df.benchmark == name]
        if len(d):
            print(f'  {name:10s} {d.reci_rank_correct.mean():10.3f} '
                  f'{d.reci_rank_closed_correct.mean():14.3f} '
                  f'{d.reci_poly_rank_correct.mean():15.3f}')
    d = df[df.benchmark == 'Tuebingen']
    if len(d):
        w = d.weight.values
        print(f'  {"Tue-w":10s} '
              f'{(d.reci_rank_correct.values * w).sum() / w.sum():10.3f} '
              f'{(d.reci_rank_closed_correct.values * w).sum() / w.sum():14.3f} '
              f'{(d.reci_poly_rank_correct.values * w).sum() / w.sum():15.3f}')
    synth = [b for b in df.benchmark.unique() if b != 'Tuebingen']
    if synth:
        print(f'  {"macro":10s} '
              f'{np.mean([df[df.benchmark == b].reci_rank_correct.mean() for b in synth]):10.3f} '
              f'{np.mean([df[df.benchmark == b].reci_rank_closed_correct.mean() for b in synth]):14.3f} '
              f'{np.mean([df[df.benchmark == b].reci_poly_rank_correct.mean() for b in synth]):15.3f}')
    counts = df.degree.value_counts().sort_index()
    print('\nmodal selected degree, POLY on ranks: '
          + ', '.join(f'k={k}: {v}' for k, v in counts.items()))


if __name__ == '__main__':
    main()
