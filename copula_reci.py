"""GDECI against RECI-type regression-error rules, all on the copula scale.

GDECI never sees the raw data: both variables first go through the empirical
probability integral transform T_unif, u_k = rank_k / (n + 1), ties broken at
random.  RECI, as Table 1(b) runs it, sees the raw data and only min-max rescales
it.  This experiment removes that difference.  Every pair is mapped to the
copula scale exactly as GDECI maps it, the two RECI configurations of
Table 1(b) are applied to the ranks unchanged, and a kernel-regression RECI is
added:

    GDECI            lap_nlogn.score on (u, v), multiplier from bandwidth.json
    RECI o T_unif    cdt.causality.pairwise.RECI(degree=3) on (u, v), as in
                     loci_dataset_benchmark/run_reci.py (same gelsy driver, same
                     closed-form check of every score)
    RECI_poly o T_unif
                     run_reci_poly.RECIPoly on (u, v): POLY class, degree
                     k in [1, 9] chosen per pair by 5-fold strided CV error
    NW-RECI o T_unif Nadaraya-Watson regression with GDECI's Gaussian kernel on
                     the rank grid; decide by the smaller leave-one-out MSE.
                     The bandwidth sigma = m * median|u_i - u_j| is chosen per
                     pair by leave-one-out error summed over both directions, m
                     on NW_GRID -- the same label-free, joint choice that
                     RECI_poly makes for its degree
    NW-RECI(opt) o T_unif
                     the same rule at one frozen multiplier, selected exactly
                     as GDECI's (same 300 CDT pairs, grid, criterion and tie
                     rule) by select_nw_bandwidth.py -> nw_bandwidth.json.
                     GDECI and NW(opt) are tuned identically and differ only
                     in the score: this is the like-for-like comparison
    NW-RECI(GDECI sigma) o T_unif
                     the same rule at GDECI's own multiplier, i.e. on exactly
                     the kernel graph GDECI uses (diagnostic: regression error
                     against Dirichlet energy on identical graphs)

The Nadaraya-Watson fit is `select_nw_bandwidth.nw_loo_mse`: on the rank grid
the kernel matrix is Toeplitz, so the leave-one-out fit
fitted_i = (sum_j W_ij y_j - W_ii y_i) / (d_i - W_ii) is an FFT convolution,
O(n log n) per bandwidth.  A bandwidth whose leave-one-out weights fall below
NW_MIN_WEIGHT anywhere gives no fit; in the CV search it is skipped.

Statistics.  Per suite: exact two-sided sign test on the pairs where the two
seed-averaged correctnesses differ, with Holm's correction over the 13 suites.
Macro difference over the 12 synthetic suites: paired sign-flip permutation
test, flipping each pair's difference independently (PERMUTATIONS draws).
Each comparison is also repeated without Multi, the suite that dominates the
pooled differences.

Transform, exactly as GDECI's:
  * `lap_nlogn.rank_grid(v, rng)`, the cause ranked before the effect from one
    generator `np.random.default_rng(seed)`, the same draws `lap_nlogn.score`
    makes, so all three methods see the same (u, v) for a given seed;
  * seeds 0-9 when either variable has ties, seed 0 otherwise (tie-free ranks
    do not depend on the seed); a pair's correctness is the mean over its seeds;
  * decisions are strict: an exact tie in a score counts as an error.

RECI's own min-max rescaling maps k/(n+1) to (k-1)/(n-1), an increasing affine
map, so it leaves the comparison on the copula scale.  Both marginals are then
the same uniform grid, which removes the marginal-variance effect that dominates
the toolbox default on raw data (see run_reci_poly.py --diagnose).

RECIPoly caches its degree under a key built from (n, sum, sum of squares) of
the two variables.  On the copula scale every pair of size n has the same key,
so a shared instance would reuse one pair's degree for the next.  A fresh
instance is used for every (pair, seed); the degree is still chosen jointly for
both directions, from the covariates alone.

Causal labels are used only to score the decisions.

    python copula_reci.py                    # all 1899 pairs -> results/copula_reci.csv
    python copula_reci.py --summary          # report from the saved per-pair file
    python copula_reci.py --m 0.07362 --out loci_dataset_benchmark/results/copula_reci_m0.07362.csv
                                             # GDECI at the multiplier of the paper's table

nw_bandwidth.json must exist (python select_nw_bandwidth.py), unless --m-nw is given.

With the multiplier of loci_dataset_benchmark/results/per_pair.csv, GDECI is
checked pair by pair against that file's `unif_correct`.
"""
import os

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.join(ROOT, 'loci_dataset_benchmark')
sys.path.insert(0, BENCH_DIR)
sys.path.insert(0, ROOT)

import datasets as D
from bandwidth_config import LEGACY_MULTIPLIERS, load_multiplier
from lap_nlogn import rank_grid, score as gdeci_score
from select_nw_bandwidth import DEFAULT_PATH as NW_PATH, nw_loo_mse
from run_reci import closed_form_mse              # also forces the gelsy driver
from run_reci_poly import RECIPoly
from cdt.causality.pairwise import RECI

TIE_SEEDS = tuple(range(10))
# Candidate multipliers for the Nadaraya-Watson bandwidth: log-spaced over the
# range searched by select_bandwidth.py.
NW_GRID = tuple(float(f'{m:.4g}') for m in np.geomspace(0.005, 2.0, 41))
METHODS = ('gdeci', 'reci', 'reci_poly', 'nw_reci', 'nw_reci_opt', 'nw_reci_gm')
LABELS = {'gdeci': 'GDECI', 'reci': 'RECI o T_unif', 'reci_poly': 'RECI_poly o T_unif',
          'nw_reci': 'NW-RECI o T_unif (LOO-CV bandwidth per pair)',
          'nw_reci_opt': 'NW-RECI o T_unif (opt: bandwidth selected like GDECI\'s)',
          'nw_reci_gm': 'NW-RECI o T_unif (GDECI sigma)'}
SHORT = {'reci': 'RECI', 'reci_poly': 'RECI_poly', 'nw_reci': 'NW(CV)',
         'nw_reci_opt': 'NW(opt)', 'nw_reci_gm': 'NW(Gs)'}
PERMUTATIONS = 20000
PERMUTATION_SEED = 0
DEFAULT_OUT = os.path.join(BENCH_DIR, 'results', 'copula_reci.csv')


def has_ties(v):
    return len(np.unique(v)) < len(v)


def nw_reci(u, v):
    """(forward, reverse, m): LOO errors at the bandwidth chosen by LOO error."""
    errors = [nw_loo_mse(u, v, m) for m in NW_GRID]
    i = int(np.argmin([f + r for f, r in errors]))
    return errors[i] + (NW_GRID[i],)


def score_pair(task):
    """Per-seed decisions of every method on one pair, on the copula scale."""
    name, pid, cause, effect, weight, m, m_nw = task
    seeds = TIE_SEEDS if (has_ties(cause) or has_ties(effect)) else TIE_SEEDS[:1]
    reci = RECI(degree=3)
    out = []
    for s in seeds:
        # The same generator and draw order as lap_nlogn.score, hence the same ranks.
        rng = np.random.default_rng(s)
        u, v = rank_grid(cause, rng), rank_grid(effect, rng)
        f, r, _ = gdeci_score(cause, effect, m, np.random.default_rng(s))
        s_reci = float(reci.predict_proba((u, v)))
        s_closed = closed_form_mse(v, u) - closed_form_mse(u, v)
        poly = RECIPoly()                          # fresh: see the module docstring
        s_poly = float(poly.predict_proba((u, v)))
        nw_f, nw_r, nw_m = nw_reci(u, v)
        gm_f, gm_r = nw_loo_mse(u, v, m)
        op_f, op_r = nw_loo_mse(u, v, m_nw)
        out.append(dict(benchmark=name, pair_id=pid, n=len(cause), weight=weight,
                        seed=s, m_rank=m, m_nw=m_nw,
                        gdeci_fwd=f, gdeci_rev=r, gdeci_correct=float(f < r),
                        reci=s_reci, reci_closed=s_closed,
                        reci_correct=float(s_reci > 0),
                        reci_poly=s_poly, reci_poly_degree=poly.degree_for(u, v),
                        reci_poly_correct=float(s_poly > 0),
                        nw_reci_fwd=nw_f, nw_reci_rev=nw_r, nw_reci_m=nw_m,
                        nw_reci_correct=float(nw_f < nw_r),
                        nw_reci_opt_fwd=op_f, nw_reci_opt_rev=op_r,
                        nw_reci_opt_correct=float(op_f < op_r),
                        nw_reci_gm_fwd=gm_f, nw_reci_gm_rev=gm_r,
                        nw_reci_gm_correct=float(gm_f < gm_r)))
    return out


def run(m, m_nw, jobs, out):
    tasks = [(name, pid, c, e, w, m, m_nw)
             for name, _, _, _ in D.BENCHMARKS
             for pid, c, e, w in D.load(name)]
    print(f'{len(tasks)} pairs, GDECI m = {m:g}, NW(opt) m = {m_nw:g}, jobs = {jobs}',
          flush=True)
    t0 = time.time()
    if jobs > 1:
        from multiprocessing import Pool
        with Pool(jobs) as pool:
            chunks = pool.map(score_pair, tasks, chunksize=4)
    else:
        chunks = [score_pair(t) for t in tasks]
    df = pd.DataFrame([r for c in chunks for r in c])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    df.to_csv(out, index=False)
    print(f'scored {len(df)} pair-seeds in {time.time() - t0:.0f}s; wrote {out}')
    return df


def per_pair(df):
    """Seed-averaged correctness, one row per pair."""
    cols = {f'{k}_correct': 'mean' for k in METHODS}
    cols.update(n='first', weight='first', m_rank='first', m_nw='first', seed='count')
    p = df.groupby(['benchmark', 'pair_id'], sort=False).agg(cols).reset_index()
    return p.rename(columns={f'{k}_correct': k for k in METHODS} | {'seed': 'n_seeds'})


def checks(df, pp):
    """Numerical checks; returns the number of problems found."""
    problems = 0
    dev = (df.reci - df.reci_closed).abs()
    flips = (df.reci > 0) != (df.reci_closed > 0)
    print(f'RECI o T_unif: max |CDT score - closed form| = {dev.max():.2e}, '
          f'sign disagreements on {int(flips.sum())} of {len(df)} pair-seeds')
    if flips.any():
        worst = df.loc[flips, 'reci_closed'].abs().max()
        print(f'  largest |closed-form score| among them: {worst:.1e}')

    ref_path = os.path.join(BENCH_DIR, 'results', 'per_pair.csv')
    m = float(pp.m_rank.iloc[0])
    if os.path.exists(ref_path):
        ref = pd.read_csv(ref_path)
        ref_m = (float(ref.m_rank.iloc[0]) if 'm_rank' in ref
                 else LEGACY_MULTIPLIERS['rank'])
        if np.isclose(ref_m, m, rtol=0, atol=1e-12):
            j = pp.merge(ref[['benchmark', 'pair_id', 'unif_correct']],
                         on=['benchmark', 'pair_id'])
            bad = int((~np.isclose(j.gdeci, j.unif_correct)).sum())
            print(f'GDECI vs per_pair.csv unif_correct (m = {m:g}): '
                  f'{len(j) - bad} of {len(j)} pairs identical')
            problems += bad
        else:
            print(f'GDECI vs per_pair.csv: skipped (that file was computed at '
                  f'm = {ref_m:g}, this run at m = {m:g})')
    return problems


def raw_reference():
    """Seed-free accuracies of the two RECI columns of Table 1(b), on raw data."""
    out = {}
    for key, fname, col in (('reci', 'reci.csv', 'reci'),
                            ('reci_poly', 'reci_poly.csv', 'reci_poly')):
        path = os.path.join(BENCH_DIR, 'results', fname)
        if os.path.exists(path):
            r = pd.read_csv(path)
            out[key] = r.assign(correct=(r[col] > 0).astype(float))
    return out


def suite_rows(pp):
    """Accuracy rows in the order of Table 1(b), incl. weighted Tuebingen and macro."""
    order = [b[0] for b in D.BENCHMARKS]
    rows = []
    for b in order:
        d = pp[pp.benchmark == b]
        rows.append(dict(row=b, mask=pp.benchmark == b, weights=None, n=len(d)))
    t = pp.benchmark == 'Tuebingen'
    rows.append(dict(row='Tuebingen, weighted', mask=t, weights=pp.weight, n=int(t.sum())))
    return rows


def accuracy(values, mask, weights=None):
    if weights is None:
        return float(values[mask].mean())
    w = weights[mask]
    return float((values[mask] * w).sum() / w.sum())


def report(df):
    pp = per_pair(df)
    problems = checks(df, pp)
    raw = raw_reference()
    syn = list(D.SYNTHETIC)
    rows = suite_rows(pp)
    others = METHODS[1:]

    print(f'\nAccuracy (pairs with ties: mean over tie seeds 0-9); GDECI m = '
          f'{pp.m_rank.iloc[0]:g}, NW(opt) m = {pp.m_nw.iloc[0]:g}')
    print('all columns but "raw" on the copula scale.  NW = Nadaraya-Watson RECI: CV = '
          'bandwidth by leave-one-out per pair, opt = selected like GDECI\'s, '
          'Gs = GDECI\'s sigma')
    print(f'{"benchmark":28s} {"pairs":>5s} {"GDECI":>6s} '
          + ' '.join(f'{SHORT[k]:>9s}' for k in others)
          + f'  | raw: {"RECI":>5s} {"RECI_poly":>9s}')
    acc = {}
    for r in rows:
        acc[r['row']] = {k: accuracy(pp[k], r['mask'], r['weights']) for k in METHODS}
        rawacc = []
        for k in ('reci', 'reci_poly'):
            if k in raw:
                j = pp[r['mask']][['benchmark', 'pair_id', 'weight']].merge(
                    raw[k][['benchmark', 'pair_id', 'correct']], on=['benchmark', 'pair_id'])
                w = j.weight if r['weights'] is not None else None
                rawacc.append(accuracy(j.correct, np.ones(len(j), bool), w))
            else:
                rawacc.append(np.nan)
        a = acc[r['row']]
        print(f'{r["row"]:28s} {r["n"]:5d} {a["gdeci"]:6.3f} '
              + ' '.join(f'{a[k]:9.3f}' for k in others)
              + f'  |      {rawacc[0]:5.3f} {rawacc[1]:9.3f}')
    macro = {k: np.mean([acc[b][k] for b in syn]) for k in METHODS}
    raw_macro = [np.mean([raw[k][raw[k].benchmark == b].correct.mean() for b in syn])
                 if k in raw else np.nan for k in ('reci', 'reci_poly')]
    print(f'{"macro mean, 12 non-Tuebingen":28s} {int(pp.benchmark.isin(syn).sum()):5d} '
          f'{macro["gdeci"]:6.3f} ' + ' '.join(f'{macro[k]:9.3f}' for k in others)
          + f'  |      {raw_macro[0]:5.3f} {raw_macro[1]:9.3f}')

    summary = {k: compare(pp, rows, acc, macro, k) for k in others}
    overview(summary, acc, macro)

    degrees = df.groupby(['benchmark', 'pair_id']).reci_poly_degree.agg(
        lambda s: s.mode().iloc[0]).value_counts().sort_index()
    print('\nRECI_poly o T_unif, selected degree (mode over seeds) over all pairs: '
          + ', '.join(f'k={k}: {v}' for k, v in degrees.items()))
    chosen = df.nw_reci_m
    print(f'NW-RECI o T_unif (CV), LOO-selected multiplier over all pair-seeds: quartiles '
          f'{np.round(chosen.quantile([.25, .5, .75]).values, 4).tolist()}, '
          f'at the grid ends {int((chosen == NW_GRID[0]).sum())} / '
          f'{int((chosen == NW_GRID[-1]).sum())} of {len(chosen)}')
    if problems:
        sys.exit(f'{problems} check(s) failed')


def holm(pvalues):
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def sign_test(d, k):
    """(GDECI better, other better, exact two-sided p) over the pairs of d."""
    better, worse = int((d.gdeci > d[k]).sum()), int((d.gdeci < d[k]).sum())
    return better, worse, (binomtest(better, better + worse).pvalue
                           if better + worse else 1.0)


def macro_permutation(pp, k, suites):
    """Macro accuracy difference over `suites` and its sign-flip permutation p."""
    d = pp[pp.benchmark.isin(suites)]
    diff = (d.gdeci - d[k]).values
    groups = [np.flatnonzero(d.benchmark.values == b) for b in suites]
    weights = np.zeros(len(diff))
    for g in groups:
        weights[g] = 1.0 / (len(g) * len(groups))
    observed = float(diff @ weights)
    rng = np.random.default_rng(PERMUTATION_SEED)
    signs = rng.choice([-1.0, 1.0], size=(PERMUTATIONS, len(diff)))
    null = signs @ (diff * weights)
    return observed, float((np.abs(null) >= abs(observed) - 1e-15).mean())


def fmt_p(p):
    """A permutation p-value; zero hits are reported as a bound."""
    return f'<{1 / PERMUTATIONS:.0e}' if p == 0 else f'{p:.2g}'


def compare(pp, rows, acc, macro, k):
    """GDECI against one rule: per suite, pooled and macro; returns a summary."""
    print(f'\n=== GDECI vs {LABELS[k]} ===')
    print('A pair counts for GDECI when its seed-averaged correctness is higher than the')
    print('other rule\'s.  p: exact two-sided sign test on those pairs; p_Holm: Holm over')
    print('the 13 suites (the weighted Tuebingen row repeats the unweighted test).')
    print(f'{"benchmark":28s} {"diff":>7s} {"GDECI better":>12s} {"other better":>12s} '
          f'{"p":>8s} {"p_Holm":>8s}  verdict')
    tests = [sign_test(pp[r['mask']], k) for r in rows]
    suites = [r['row'] for r in rows if r['row'] != 'Tuebingen, weighted']
    adjusted = dict(zip(suites, holm([t[2] for r, t in zip(rows, tests)
                                      if r['row'] != 'Tuebingen, weighted'])))
    adjusted['Tuebingen, weighted'] = adjusted['Tuebingen']
    tally = {'win': [], 'loss': [], 'equal': []}
    for r, (better, worse, p) in zip(rows, tests):
        diff = acc[r['row']]['gdeci'] - acc[r['row']][k]
        outcome = 'win' if diff > 1e-12 else ('loss' if diff < -1e-12 else 'equal')
        mark = '**' if adjusted[r['row']] < 0.05 else ('*' if p < 0.05 else '')
        verdict = {'win': 'GDECI outperforms', 'loss': 'GDECI outperformed',
                   'equal': 'equal'}[outcome]
        print(f'{r["row"]:28s} {diff:+7.3f} {better:12d} {worse:12d} {p:8.2g} '
              f'{adjusted[r["row"]]:8.2g}  {verdict} {mark}')
        if r['row'] != 'Tuebingen, weighted':
            tally[outcome].append((r['row'], p, adjusted[r['row']]))
    print('  * p < 0.05 uncorrected; ** also after Holm')

    syn = list(D.SYNTHETIC)
    pooled = {}
    for label, mask in (('all pairs', np.ones(len(pp), bool)),
                        ('all but Multi', (pp.benchmark != 'Multi').values)):
        pooled[label] = sign_test(pp[mask], k)
        b, w, p = pooled[label]
        print(f'{label + ", pooled":28s} {pp[mask].gdeci.mean() - pp[mask][k].mean():+7.3f} '
              f'{b:12d} {w:12d} {p:8.2g}')
    macro_all = macro_permutation(pp, k, syn)
    macro_nomulti = macro_permutation(pp, k, [b for b in syn if b != 'Multi'])
    print(f'{"macro, 12 synthetic":28s} {macro_all[0]:+7.3f}   permutation p = '
          f'{fmt_p(macro_all[1])}')
    print(f'{"macro, 11 synth. w/o Multi":28s} {macro_nomulti[0]:+7.3f}   permutation p = '
          f'{fmt_p(macro_nomulti[1])}')

    for key, text in (('win', 'GDECI outperforms'), ('loss', 'GDECI is outperformed'),
                      ('equal', 'equal')):
        items = tally[key]
        note = ''
        if key != 'equal':
            sig = [s for s, p, _ in items if p < 0.05]
            sig_holm = [s for s, _, q in items if q < 0.05]
            note = (f' ({len(sig)} significant: {", ".join(sig) or "-"}; after Holm '
                    f'{len(sig_holm)}: {", ".join(sig_holm) or "-"})')
        print(f'{text:22s} on {len(items):2d} of {len(suites)} suites{note}'
              + (f'  [{", ".join(s for s, _, _ in items)}]' if items else ''))
    wins, losses = len(tally['win']), len(tally['loss'])
    suite_p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    print(f'suite-level sign test, {wins} wins vs {losses} losses: p = {suite_p:.2g}')
    return dict(tally=tally, suite_p=suite_p, pooled=pooled,
                macro_all=macro_all, macro_nomulti=macro_nomulti)


def overview(summary, acc, macro):
    """One line per competitor: GDECI's standing against it."""
    print('\n=== Overview: GDECI against each copula-scale rule ===')
    print(f'{"rule":10s} {"macro":>6s} {"Tue":>6s} {"Tue-w":>6s} | {"suites W/L/=":>12s} '
          f'{"sig W/L":>7s} {"Holm W/L":>8s} {"suite p":>7s} | {"pairs W:L":>9s} {"p":>8s} '
          f'{"w/o Multi":>9s} {"p":>6s} | {"d macro":>7s} {"p":>6s} {"w/o Multi":>9s} {"p":>6s}')
    print(f'{"GDECI":10s} {macro["gdeci"]:6.3f} {acc["Tuebingen"]["gdeci"]:6.3f} '
          f'{acc["Tuebingen, weighted"]["gdeci"]:6.3f} |')
    for k, s in summary.items():
        t = s['tally']
        sig = lambda key, i: sum(x[i] < 0.05 for x in t[key])
        b, w, p = s['pooled']['all pairs']
        b2, w2, p2 = s['pooled']['all but Multi']
        print(f'{SHORT[k]:10s} {macro[k]:6.3f} {acc["Tuebingen"][k]:6.3f} '
              f'{acc["Tuebingen, weighted"][k]:6.3f} | '
              f'{len(t["win"]):>4d}/{len(t["loss"])}/{len(t["equal"])}{"":4s} '
              f'{sig("win", 1):>3d}/{sig("loss", 1):<3d} {sig("win", 2):>4d}/{sig("loss", 2):<3d} '
              f'{s["suite_p"]:7.2g} | {b:>4d}:{w:<4d} {p:8.2g} {b2:>4d}:{w2:<4d} {p2:6.2g} | '
              f'{s["macro_all"][0]:+7.3f} {fmt_p(s["macro_all"][1]):>6s} '
              f'{s["macro_nomulti"][0]:+9.3f} {fmt_p(s["macro_nomulti"][1]):>6s}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--m', type=float, default=None,
                    help='GDECI rank multiplier (default: bandwidth.json)')
    ap.add_argument('--m-nw', type=float, default=None,
                    help='NW(opt) multiplier (default: nw_bandwidth.json)')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--summary', action='store_true',
                    help='report from the saved per-pair file without rescoring')
    args = ap.parse_args()
    if args.summary:
        df = pd.read_csv(args.out)
    else:
        if not os.path.isdir(D.DATA_DIR):
            sys.exit(f'missing {D.DATA_DIR}; run: git submodule update --init loci')
        m = load_multiplier('rank') if args.m is None else args.m
        if args.m_nw is None and not os.path.exists(NW_PATH):
            sys.exit(f'missing {NW_PATH}; run: python select_nw_bandwidth.py')
        m_nw = load_multiplier('rank', NW_PATH) if args.m_nw is None else args.m_nw
        df = run(m, m_nw, args.jobs, args.out)
    report(df)


if __name__ == '__main__':
    main()
