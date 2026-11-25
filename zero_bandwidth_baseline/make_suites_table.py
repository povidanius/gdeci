"""Per-suite accuracy table of the ablation (Table tab:zero-bw-suites) with
significance markers, written to zero_bandwidth_baseline/suites_table.tex.

Inputs (pair-level correctness, averaged over tie-breaking seeds 0-9):
  zero_bandwidth_baseline/per_pair.csv           GDECI, R1-R4
  loci_dataset_benchmark/results/copula_reci.csv MON, POLY, NW(opt)  (per seed)

Tests, GDECI against each rule, two-sided:
  * each suite (12 synthetic + Tuebingen): exact sign test, i.e. binomial test
    at 1/2 of the numbers of pairs on which each method is correct more often
    across the tie seeds;
  * weighted Tuebingen: sign-flip permutation test of the weighted accuracy
    difference sum_i w_i d_i / sum_i w_i, d_i = GDECI - rule correctness,
    flipping each nonzero d_i independently (PERMUTATIONS Monte-Carlo draws,
    p = (count + 1) / (draws + 1));
  * pooled (all 1,899 pairs): the same exact sign test;
  * synthetic macro: exact sign-flip permutation test over the 12 synthetic
    suite differences (all 2^12 sign patterns), statistic |mean difference|;
  * Holm correction over the 16 tests of each column.

    python zero_bandwidth_baseline/make_suites_table.py
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'loci_dataset_benchmark'))
import datasets as D  # noqa: E402

OUT = os.path.join(HERE, 'suites_table.tex')
PERMUTATIONS = 1_000_000
PERMUTATION_SEED = 0
COLS = ['rice_correct', 'hkt2_correct', 'hkt3_correct', 'gamboa_correct',
        'reci_correct', 'reci_poly_correct', 'nw_reci_opt_correct']
SUITES = [b[0] for b in D.BENCHMARKS]
WEIGHTED = 'Tuebingen, weighted'
POOLED = 'Pooled'
MACRO = 'Synthetic macro'


def load():
    zb = pd.read_csv(os.path.join(HERE, 'per_pair.csv'))
    cr = pd.read_csv(os.path.join(ROOT, 'loci_dataset_benchmark', 'results',
                                  'copula_reci.csv'))
    cp = (cr.groupby(['benchmark', 'pair_id'], sort=False)
          [['gdeci_correct', 'reci_correct', 'reci_poly_correct',
            'nw_reci_opt_correct']].mean().reset_index())
    m = zb.merge(cp, on=['benchmark', 'pair_id'], suffixes=('', '_c'),
                 validate='one_to_one')
    assert len(m) == len(zb) == 1899
    assert np.allclose(m.gdeci_correct, m.gdeci_correct_c), 'GDECI differs'
    return m


def sign_test(g, r):
    w = int((g > r + 1e-12).sum())
    l = int((r > g + 1e-12).sum())
    return (binomtest(w, w + l).pvalue if w + l else 1.0), np.sign(w - l)


def weighted_flip_test(g, r, weight, rng):
    d = g - r
    wd = (weight * d)[np.abs(d) > 1e-12]
    obs = abs(wd.sum())
    count, done = 0, 0
    while done < PERMUTATIONS:
        k = min(100_000, PERMUTATIONS - done)
        signs = rng.choice([-1.0, 1.0], size=(k, len(wd)))
        count += int((np.abs(signs @ wd) >= obs - 1e-12).sum())
        done += k
    return (count + 1) / (PERMUTATIONS + 1), np.sign(wd.sum())


def suite_flip_test(m, c):
    d = np.array([m[m.benchmark == s].gdeci_correct.mean() -
                  m[m.benchmark == s][c].mean() for s in D.SYNTHETIC])
    null = np.array([np.mean(np.array(sg) * d)
                     for sg in itertools.product([-1.0, 1.0], repeat=len(d))])
    return float(np.mean(np.abs(null) >= abs(d.mean()) - 1e-12)), np.sign(d.mean())


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def markers(m):
    rng = np.random.default_rng(PERMUTATION_SEED)
    tue = m[m.benchmark == 'Tuebingen']
    out, pvals = {}, {}
    for c in COLS:
        names, ps, dirs = [], [], []
        for s in SUITES:
            x = m[m.benchmark == s]
            p, d = sign_test(x.gdeci_correct.values, x[c].values)
            names.append(s), ps.append(p), dirs.append(d)
        p, d = weighted_flip_test(tue.gdeci_correct.values, tue[c].values,
                                  tue.weight.values, rng)
        names.append(WEIGHTED), ps.append(p), dirs.append(d)
        p, d = sign_test(m.gdeci_correct.values, m[c].values)
        names.append(POOLED), ps.append(p), dirs.append(d)
        p, d = suite_flip_test(m, c)
        names.append(MACRO), ps.append(p), dirs.append(d)
        for name, p, ph, d in zip(names, ps, holm(ps), dirs):
            pvals[(name, c)] = (p, ph, d)
            if p >= 0.05:
                out[(name, c)] = r'\sigN'
            elif d > 0:
                out[(name, c)] = r'\sigB' if ph < 0.05 else r'\sigb'
            else:
                out[(name, c)] = r'\sigW' if ph < 0.05 else r'\sigw'
    return out, pvals


HEADER = r'''\begin{table}[!htbp]
\centering
\providecommand{\sigB}{$^{\blacktriangledown}$}
\providecommand{\sigb}{$^{\triangledown}$}
\providecommand{\sigW}{$^{\blacktriangle}$}
\providecommand{\sigw}{$^{\vartriangle}$}
\providecommand{\sigN}{\hphantom{$^{\blacktriangledown}$}}
\caption{Copula-scale orientation accuracy for GDECI. Pooled accuracy weights all
1,899 pairs equally. For each baseline, Holm correction covers the 16 two-sided comparisons
with GDECI on the 12 synthetic suites, the two T\"ubingen summaries, the pooled
accuracy and the synthetic macro accuracy.
The synthetic suites, unweighted T\"ubingen and the pooled row use an exact sign test
on which method is correct more often per pair across seeds, excluding
ties. Weighted T\"ubingen uses $10^6$ random sign flips of the weighted
per-pair differences. The synthetic macro row uses all $2^{12}$ sign flips of
the 12 suite differences. A filled triangle (\sigB) marks higher accuracy
for GDECI at $p_{\mathrm{Holm}}<0.05$. An open triangle (\sigb) marks
$p<0.05$ before correction only. Among comparisons favoring a baseline,
the smallest unadjusted $p$ was $0.052$ (NW(opt) on Cha).}
\label{tab:zero-bw-suites}
\small
\setlength{\tabcolsep}{2.3pt}
\begin{tabular}{@{}lr*{8}{c}@{}}
\toprule
 & & & \multicolumn{4}{c}{Difference estimators}
     & \multicolumn{3}{c}{RECI}\\
\cmidrule(lr){4-7}\cmidrule(l){8-10}
Benchmark & Pairs & GDECI & $R_1$ & $R_2$ & $R_3$ & $R_4$
          & MON & POLY & NW(opt)\\
\midrule'''


def main():
    m = load()
    mark, pvals = markers(m)
    lines = [HEADER]
    syn = m[m.benchmark.isin(D.SYNTHETIC)]
    order = [x for x in SUITES if x != 'Tuebingen'] + [POOLED, MACRO, 'Tuebingen', WEIGHTED]
    for s in order:
        if s == POOLED:
            n, acc = '1{,}899', (lambda c: m[c].mean())
        elif s == MACRO:
            n, acc = '1{,}800', (lambda c: syn.groupby('benchmark')[c].mean().mean())
        else:
            x = m[m.benchmark == ('Tuebingen' if s == WEIGHTED else s)]
            n = str(len(x))
            acc = ((lambda c, x=x: np.average(x[c], weights=x.weight)) if s == WEIGHTED
                   else (lambda c, x=x: x[c].mean()))
        if s == POOLED:
            lines.append(r'\midrule')
        label = s.replace('Tuebingen', r'T\"ubingen')
        cells = [f'{acc("gdeci_correct"):.3f}'] + \
                [f'{acc(c):.3f}{mark[(s, c)]}' for c in COLS]
        lines.append(f'{label} & {n} & ' + ' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    with open(OUT, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    losses = [(k, v) for k, v in pvals.items() if v[2] < 0]
    k, v = min(losses, key=lambda kv: kv[1][0])
    print(f'wrote {OUT}')
    print(f'smallest p among rows where GDECI is less accurate: {v[0]:.3f} '
          f'({k[1]} on {k[0]})')
    print('weighted Tuebingen:', {c: f'p={pvals[(WEIGHTED, c)][0]:.4f}, '
                                    f'Holm={pvals[(WEIGHTED, c)][1]:.3f}'
                                  for c in COLS})


if __name__ == '__main__':
    main()
