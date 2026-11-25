#!/usr/bin/env python
"""Paired statistical comparison of GDECI against all four RECI columns.

A table of accuracies with marginal confidence intervals cannot establish that
one method beats another: the intervals are not paired, and overlapping
intervals neither prove nor disprove a difference.  Every method here is scored
on the *same* pairs, so the comparison is paired and the right unit of analysis
is the per-pair difference

    d_i = correct_GDECI(i) - correct_RECI(i)   in [-1, 1].

Per-pair correctness is a fraction, not a bit, for the columns that break rank
ties at random and average the decision over ten seeds (GDECI itself, and the
two rank-transformed RECI columns; see run_benchmark.unif_over_seeds and
run_reci_rank.py).  The tests below therefore never assume binary outcomes:

  permutation   Sign-flip (randomization) test on the d_i.  Under the null that
                the two methods are exchangeable on a pair, the sign of d_i is
                symmetric, so the reference distribution is obtained by flipping
                each d_i independently.  Pairs with d_i = 0 are unaffected by a
                flip and so contribute nothing, exactly as McNemar discards
                concordant pairs.  Two-sided, with the (1 + #) / (1 + B)
                correction, so the p-value is never reported as 0.
  bootstrap     Stratified bootstrap over pairs for the 95% interval of the
                effect itself, resampling within each suite -- the same scheme
                make_main_table.py uses for its macro rows.
  McNemar       Exact binomial test on the subset of pairs where BOTH methods
                return a hard 0/1 decision, i.e. no tie averaging.  This is the
                classical, assumption-free paired test; it is reported beside
                the permutation test as a check that the fractional pairs are
                not driving the result.  b = pairs only GDECI gets right,
                c = pairs only RECI gets right.

Macro comparison.  The headline statistic keeps the equal suite weighting of
Table 1: the macro effect is the mean over the twelve non-Tuebingen suites of
each suite's mean difference, NOT the pooled mean over 1899 pairs (which would
let the 300-pair suites dominate).  Permutation and bootstrap both recompute
that same equally weighted statistic, so the test matches the quantity reported.
The pooled row is printed as well, and labelled as such.

Multiplicity.  Holm-Bonferroni is applied within each family of tests: across
the four methods for the macro comparison, and across the fifteen rows within
each method.  Raw and adjusted p-values are both shown.

    ./compare_gdeci_vs_reci.py                     full report
    ./compare_gdeci_vs_reci.py --table             the wide benchmark table only
    ./compare_gdeci_vs_reci.py --reps 100000       more permutation resamples
    ./compare_gdeci_vs_reci.py --gdeci Lap_std_avg compare the standardized GDECI
    ./compare_gdeci_vs_reci.py --csv out.csv       also write every row as csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, 'loci_dataset_benchmark')
sys.path.insert(0, BENCH)

import datasets as D
from make_table import decisions

# (label, file in results/, column, kind); 'sign' columns are correct when > 0,
# 'fraction' columns already hold per-pair correctness averaged over tie seeds.
METHODS = [('RECI (CDT default)', 'reci.csv', 'reci', 'sign'),
           ('RECI_poly', 'reci_poly.csv', 'reci_poly', 'sign'),
           ('RECI, ranks', 'reci_rank.csv', 'reci_rank_correct', 'fraction'),
           ('RECI_poly, ranks', 'reci_rank.csv', 'reci_poly_rank_correct',
            'fraction')]
SEED = 0


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load(gdeci_key):
    """{suite: DataFrame indexed by pair_id, one column per method + weight}."""
    per_path = os.path.join(BENCH, 'results', 'per_pair.csv')
    if not os.path.exists(per_path):
        sys.exit(f'missing {per_path}; run ./run_laplacian_direct_estimator.sh')
    per = pd.read_csv(per_path)

    tables = {}
    for label, filename, col, kind in METHODS:
        path = os.path.join(BENCH, 'results', filename)
        if not os.path.exists(path):
            sys.exit(f'missing {path}; run the matching run_reci*.py first')
        tables[label] = (pd.read_csv(path), col, kind)

    out = {}
    for name, _, _, _ in D.BENCHMARKS:
        d = per[per.benchmark == name].set_index('pair_id')
        frame = pd.DataFrame(index=d.index)
        frame['GDECI'] = decisions(d)[gdeci_key].astype(float)
        frame['weight'] = d.weight.astype(float)
        for label, (table, col, kind) in tables.items():
            sub = table[table.benchmark == name].set_index('pair_id')[col]
            v = sub.astype(float)
            frame[label] = (v if kind == 'fraction' else (v > 0).astype(float)) \
                .reindex(frame.index)
        out[name] = frame
    return out, per


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #
def permutation_p(groups, weights, reps, rng):
    """Two-sided sign-flip p-value for the (possibly macro) mean difference.

    `groups` is a list of per-suite difference arrays; the statistic is the mean
    over groups of each group's (weighted) mean, so passing one group gives a
    per-suite test and passing twelve gives the equally weighted macro test.
    """
    stat = statistic(groups, weights)
    hits = 0
    draws = np.zeros(reps)
    for g, (d, w) in enumerate(zip(groups, weights)):
        if len(d) == 0:
            continue
        signs = rng.choice((-1.0, 1.0), size=(reps, len(d)))
        flipped = signs * d
        draws += (flipped @ w) / w.sum() if w is not None else flipped.mean(axis=1)
    draws /= len(groups)
    hits = int(np.sum(np.abs(draws) >= abs(stat) - 1e-15))
    return (1.0 + hits) / (1.0 + reps)


def statistic(groups, weights):
    vals = []
    for d, w in zip(groups, weights):
        if len(d) == 0:
            continue
        vals.append(float((d * w).sum() / w.sum()) if w is not None
                    else float(d.mean()))
    return float(np.mean(vals))


def bootstrap_ci(groups, weights, reps, rng):
    """Percentile 95% interval of the statistic, resampling pairs within suites."""
    draws = np.zeros(reps)
    for d, w in zip(groups, weights):
        if len(d) == 0:
            continue
        idx = rng.integers(0, len(d), size=(reps, len(d)))
        if w is None:
            draws += d[idx].mean(axis=1)
        else:
            ww = w[idx]
            draws += (d[idx] * ww).sum(axis=1) / ww.sum(axis=1)
    draws /= len([1 for d in groups if len(d)])
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def mcnemar(a, b):
    """(b, c, exact two-sided p) over pairs where both methods decide 0/1."""
    hard = np.isin(a, (0.0, 1.0)) & np.isin(b, (0.0, 1.0))
    x, y = a[hard], b[hard]
    only_a = int(np.sum((x == 1) & (y == 0)))
    only_b = int(np.sum((x == 0) & (y == 1)))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, int(hard.sum()), float('nan')
    p = 2.0 * binom.cdf(min(only_a, only_b), n, 0.5)
    return only_a, only_b, int(hard.sum()), float(min(1.0, p))


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, in the order given."""
    p = np.asarray(pvalues, float)
    ok = ~np.isnan(p)
    adj = np.full(p.shape, np.nan)
    order = np.argsort(p[ok])
    m = int(ok.sum())
    running = 0.0
    out = np.empty(m)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[ok][i])
        out[i] = min(1.0, running)
    adj[ok] = out
    return adj


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def rows_for(frames, label, synthetic, reps):
    """Every comparison row for one RECI column."""
    rng = np.random.default_rng(SEED)
    rows = []

    def add(name, groups, weights, a, b, kind):
        stat = statistic(groups, weights)
        lo, hi = bootstrap_ci(groups, weights, reps, rng)
        p = permutation_p(groups, weights, reps, rng)
        bb, cc, hard, pm = mcnemar(a, b)
        w = weights[0]
        # The displayed accuracies must use the same weighting as the effect.
        mean = (lambda v: float(np.mean(v))) if w is None else \
               (lambda v: float((v * w).sum() / w.sum()))
        rows.append(dict(row=name, kind=kind, n=len(a),
                         gdeci=mean(a), reci=mean(b),
                         delta=stat, lo=lo, hi=hi, p_perm=p,
                         b=bb, c=cc, n_hard=hard, p_mcnemar=pm))

    for name, _, _, _ in D.BENCHMARKS:
        f = frames[name].dropna(subset=['GDECI', label])
        a, b = f.GDECI.to_numpy(float), f[label].to_numpy(float)
        add(name, [a - b], [None], a, b, 'suite')

    # Tuebingen, weighted by the pairmeta dataset weights
    f = frames['Tuebingen'].dropna(subset=['GDECI', label])
    a, b, w = (f.GDECI.to_numpy(float), f[label].to_numpy(float),
               f.weight.to_numpy(float))
    add('Tuebingen, weighted', [a - b], [w], a, b, 'weighted')

    # macro: equal weight per suite, as in Table 1
    groups, A, B = [], [], []
    for name in synthetic:
        f = frames[name].dropna(subset=['GDECI', label])
        x, y = f.GDECI.to_numpy(float), f[label].to_numpy(float)
        groups.append(x - y)
        A.append(x)
        B.append(y)
    macro_a = np.concatenate(A)
    macro_b = np.concatenate(B)
    stat = statistic(groups, [None] * len(groups))
    lo, hi = bootstrap_ci(groups, [None] * len(groups), reps, rng)
    p = permutation_p(groups, [None] * len(groups), reps, rng)
    bb, cc, hard, pm = mcnemar(macro_a, macro_b)
    gd = float(np.mean([g.mean() for g in A]))
    rc = float(np.mean([g.mean() for g in B]))
    rows.append(dict(row='macro mean, 12 suites (equal weight)', kind='macro',
                     n=len(macro_a), gdeci=gd, reci=rc, delta=stat, lo=lo, hi=hi,
                     p_perm=p, b=bb, c=cc, n_hard=hard, p_mcnemar=pm))

    # pooled, for reference only
    d = macro_a - macro_b
    stat = statistic([d], [None])
    lo, hi = bootstrap_ci([d], [None], reps, rng)
    p = permutation_p([d], [None], reps, rng)
    rows.append(dict(row='pooled, 12 suites (unequal weight)', kind='pooled',
                     n=len(d), gdeci=float(macro_a.mean()),
                     reci=float(macro_b.mean()), delta=stat, lo=lo, hi=hi,
                     p_perm=p, b=bb, c=cc, n_hard=hard, p_mcnemar=pm))

    df = pd.DataFrame(rows)
    df['p_holm'] = holm(df.p_perm.values)
    df.insert(0, 'method', label)
    return df


def stars(p):
    if not np.isfinite(p):
        return '    '
    return '*** ' if p < 0.001 else '**  ' if p < 0.01 else '*   ' if p < 0.05 else 'ns  '


def print_wide(blocks, labels, gdeci_key):
    """One table: every benchmark, GDECI and all four RECI accuracies with p."""
    order = list(blocks[0].row)
    width = 19
    print(f'\n{"benchmark":34s} {"N":>5s} {gdeci_key:>7s}  '
          + ' '.join(f'{l:^{width}s}' for l in labels))
    print(f'{"":34s} {"":>5s} {"acc":>7s}  '
          + ' '.join(f'{"acc    Holm p":^{width}s}' for _ in labels))
    print('-' * (34 + 6 + 9 + (width + 1) * len(labels)))
    for name in order:
        cells = []
        for b in blocks:
            r = b[b.row == name].iloc[0]
            cells.append(f'{r.reci:.3f} {r.p_holm:8.1e}{stars(r.p_holm).strip():<4s}'
                         .ljust(width))
        first = blocks[0][blocks[0].row == name].iloc[0]
        label = name if not name.startswith('macro') and not name.startswith('pooled') \
            else '* ' + name
        if name.startswith('Tuebingen, weighted'):
            label = '* ' + name
        print(f'{label:34s} {first.n:5d} {first.gdeci:7.3f}  ' + ' '.join(cells))
    print('-' * (34 + 6 + 9 + (width + 1) * len(labels)))
    print('acc = accuracy on that row; Holm p = two-sided sign-flip permutation '
          'p-value for the PAIRED')
    print('difference against GDECI, Holm-corrected over the rows of that column.  '
          '*** <0.001, ** <0.01,')
    print('* <0.05, ns otherwise.  A p-value belongs to the comparison, not to the '
          'accuracy beside it.')
    print('Rows marked * are aggregates; the macro row weights the twelve suites '
          'equally.')


def print_block(df, label):
    print(f'\nGDECI  vs  {label}')
    print(f'  {"":37s} {"GDECI":>6s} {"RECI":>6s} {"delta":>7s} '
          f'{"95% CI":>16s} {"perm p":>9s} {"Holm":>8s}      '
          f'{"McNemar b/c":>13s} {"exact p":>9s}')
    for r in df.itertuples():
        ci = f'[{r.lo:+.3f},{r.hi:+.3f}]'
        pm = f'{r.p_mcnemar:.2e}' if np.isfinite(r.p_mcnemar) else '      ---'
        name = r.row if r.kind in ('suite', 'weighted') else '* ' + r.row
        print(f'  {name:37s} {r.gdeci:6.3f} {r.reci:6.3f} {r.delta:+7.3f} '
              f'{ci:>16s} {r.p_perm:9.2e} {r.p_holm:8.2e} {stars(r.p_holm)} '
              f'{r.b:6d}/{r.c:<6d} {pm:>9s}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--reps', type=int, default=10000,
                    help='permutation and bootstrap resamples (default 10000)')
    ap.add_argument('--gdeci', default='Lap_unif',
                    choices=['Lap_unif', 'Lap_std_avg'],
                    help='which GDECI column to compare (default: Lap_unif, '
                         'the rank-transform GDECI of Table 1)')
    ap.add_argument('--csv', default=None, help='also write every row here')
    ap.add_argument('--table', action='store_true',
                    help='print only the wide benchmark table')
    args = ap.parse_args()

    frames, per = load(args.gdeci)
    synthetic = list(D.SYNTHETIC)

    print('=' * 118)
    print(f'Paired comparison of {args.gdeci} against the four RECI columns, '
          f'{args.reps} resamples, seed {SEED}')
    ms = [c for c in ('m_rank', 'm_std') if c in per]
    if ms:
        print('per_pair.csv multipliers: '
              + ', '.join(f'{c} = {sorted(per[c].unique())}' for c in ms))
    else:
        print('per_pair.csv carries no multiplier column (written before '
              'bandwidth.json existed)')
    print('delta = accuracy(GDECI) - accuracy(RECI), paired over the same pairs; '
          'rows marked * are aggregates')
    print('=' * 118)

    blocks, labels = [], [l for l, _, _, _ in METHODS]
    for label in labels:
        df = rows_for(frames, label, synthetic, args.reps)
        blocks.append(df)
        if not args.table:
            print_block(df, label)
    print_wide(blocks, labels, args.gdeci)

    # Holm across the four macro comparisons, the headline family
    macro = pd.concat([b[b.kind == 'macro'] for b in blocks], ignore_index=True)
    macro['p_holm_across_methods'] = holm(macro.p_perm.values)
    print('\n' + '=' * 118)
    print('MACRO COMPARISON, equal weight per suite -- Holm-corrected across the '
          'four methods (the headline family)')
    print(f'  {"method":22s} {"GDECI":>6s} {"RECI":>6s} {"delta":>7s} '
          f'{"95% CI":>16s} {"perm p":>9s} {"Holm(4)":>9s}')
    for r in macro.itertuples():
        print(f'  {r.method:22s} {r.gdeci:6.3f} {r.reci:6.3f} {r.delta:+7.3f} '
              f'[{r.lo:+.3f},{r.hi:+.3f}] {r.p_perm:9.2e} '
              f'{r.p_holm_across_methods:9.2e} {stars(r.p_holm_across_methods)}')
    print('=' * 118)
    sig = macro[(macro.p_holm_across_methods < 0.05) & (macro.delta > 0)]
    print(f'GDECI is significantly better (Holm < 0.05, equal suite weighting) '
          f'than {len(sig)} of {len(macro)} RECI columns'
          + (': ' + ', '.join(sig.method) if len(sig) else ''))
    worse = macro[(macro.p_holm_across_methods < 0.05) & (macro.delta < 0)]
    if len(worse):
        print('significantly WORSE than: ' + ', '.join(worse.method))
    undec = macro[macro.p_holm_across_methods >= 0.05]
    if len(undec):
        print('not separated at Holm < 0.05: ' + ', '.join(undec.method))

    if args.csv:
        out = pd.concat(blocks, ignore_index=True)
        out.to_csv(args.csv, index=False)
        print('wrote', args.csv)


if __name__ == '__main__':
    main()
