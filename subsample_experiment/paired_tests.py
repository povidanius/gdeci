"""Paired tests of accuracy differences for the subsample experiment.

Unit of analysis: the benchmark pair.  For pair i and method k, c_ik in [0, 1] is the
fraction of its evaluations (10 subsamples of size n, or the tie seeds at full size)
on which k orients the pair correctly; accuracy is the mean of c_ik over pairs.  The
quantity tested is the one reported, the accuracy difference, through the per-pair
differences d_i = c_i,GDECI - c_i,baseline:

  * suites, unweighted Tuebingen, pooled: paired sign-flip permutation test of
    H0: E d = 0 with the studentized statistic t = sqrt(k) mean(d) / sd(d), each
    d_i's sign flipped independently (FLIPS Monte-Carlo draws, p = (count+1)/(B+1)).
    Exact under H0: d_i symmetric about 0 (the two methods' labels are exchangeable
    within a pair, which they are when both see the same data and are equally good);
    studentization keeps it asymptotically valid for E d = 0 without symmetry
    (Janssen 1999, Stat. Probab. Lett. 44:9-21).  When every d_i is in {-1, 0, 1}
    (full size without ties) it is the exact two-sided sign / McNemar test up to
    Monte-Carlo error.
  * weighted Tuebingen: the same flip test of the weighted mean (make_suites_table).
  * synthetic macro: exact sign-flip test over the 12 suite mean differences
    (2^12 patterns; make_suites_table.suite_flip_test).
  * Holm over the 16 tests of each baseline, separately at each n.
Confidence intervals: stratified bootstrap over pairs within suites (BOOT draws),
percentile 95%, for the pooled and macro differences.
"""
import numpy as np

import make_suites_table as T

FLIPS = 200_000
BOOT = 4_000
SEED = 20261124


def studentized_flip(d, rng, B=FLIPS):
    d = np.asarray(d, float)
    d = d[np.abs(d) > 1e-12]                 # zero differences carry no information
    k = len(d)
    if k == 0:
        return 1.0, 0.0
    if k == 1:
        return 1.0, float(d[0])

    def tstat(x):                            # rows of x: flipped samples
        mu = x.mean(-1)
        sd = x.std(-1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(sd > 0, np.sqrt(k) * mu / sd, np.sign(mu) * np.inf)

    obs = abs(float(tstat(d[None, :])[0]))
    count, done = 0, 0
    while done < B:
        b = min(20_000, B - done)
        s = rng.choice([-1.0, 1.0], size=(b, k))
        count += int((np.abs(tstat(s * d)) >= obs * (1 - 1e-12)).sum())
        done += b
    return (count + 1) / (B + 1), float(d.mean())


def markers(m):
    """Same layout and return value as make_suites_table.markers, mean-based tests."""
    rng = np.random.default_rng(SEED)
    tue = m[m.benchmark == "Tuebingen"]
    out, pvals = {}, {}
    for c in T.COLS:
        names, ps, dirs = [], [], []
        for s in T.SUITES:
            x = m[m.benchmark == s]
            p, d = studentized_flip((x.gdeci_correct - x[c]).to_numpy(), rng)
            names.append(s), ps.append(p), dirs.append(d)
        p, d = T.weighted_flip_test(tue.gdeci_correct.values, tue[c].values,
                                    tue.weight.values, rng)
        names.append(T.WEIGHTED), ps.append(p), dirs.append(d)
        p, d = studentized_flip((m.gdeci_correct - m[c]).to_numpy(), rng)
        names.append(T.POOLED), ps.append(p), dirs.append(d)
        p, d = T.suite_flip_test(m, c)
        names.append(T.MACRO), ps.append(p), dirs.append(d)
        for name, p, ph, d in zip(names, ps, T.holm(ps), dirs):
            pvals[(name, c)] = (p, ph, d)
            if p >= 0.05:
                out[(name, c)] = r"\sigN"
            elif d > 0:
                out[(name, c)] = r"\sigB" if ph < 0.05 else r"\sigb"
            else:
                out[(name, c)] = r"\sigW" if ph < 0.05 else r"\sigw"
    return out, pvals


def bootstrap_ci(m, c, suites):
    """Pooled and macro accuracy differences (GDECI - c) with stratified percentile CIs."""
    rng = np.random.default_rng(SEED + 1)
    groups = [(m.loc[m.benchmark == s, "gdeci_correct"] - m.loc[m.benchmark == s, c]).to_numpy()
              for s in suites]
    sizes = np.array([len(g) for g in groups])
    pooled, macro = [], []
    for _ in range(BOOT):
        means = np.array([g[rng.integers(0, len(g), len(g))].mean() for g in groups])
        pooled.append((means * sizes).sum() / sizes.sum())
        macro.append(means[[s in T.D.SYNTHETIC for s in suites]].mean())
    est = np.array([g.mean() for g in groups])
    syn = np.array([s in T.D.SYNTHETIC for s in suites])
    return {"pooled": ((est * sizes).sum() / sizes.sum(), *np.percentile(pooled, [2.5, 97.5])),
            "macro": (est[syn].mean(), *np.percentile(macro, [2.5, 97.5]))}
