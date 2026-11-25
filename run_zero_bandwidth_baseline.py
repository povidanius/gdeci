"""Does positive bandwidth help?  GDECI against a bandwidth-free zero-bandwidth baseline.

Analysis plan (fixed before the first run; every outcome is reported)
--------------------------------------------------------------------
Question.  Does GDECI at its frozen bandwidth orient more pairs correctly than the
same criterion in its zero-bandwidth limit, estimated without any bandwidth,
fitting window or extrapolation?

Zero-bandwidth baseline.  On the rank grid, sort the pairs by the candidate cause
and let z be the candidate effect in that order.  The difference-based estimator
of E Var(V | U) of order m with difference sequence d_0..d_m (sum d = 0,
sum d^2 = 1) is

    R_m(U -> V) = 1/(n - m) * sum_i (sum_k d_k z_{i+k})^2 ,

and the rule selects the direction with the smaller value (strict; an exact tie
counts as an error).

  * Primary: m = 1, d = (1, -1)/sqrt(2), the Rice (1984) estimator.  It is the
    h -> 0 limit of GDECI's own score: as the lag bandwidth h shrinks, every lag
    beyond 1 vanishes relative to lag 1 (kappa(2)/kappa(1) = exp(-3/(2h^2))), so
    E / (M - n) -> 1/(2(n-1)) * sum_i (z_{i+1} - z_i)^2 = R_1, and M is equal in
    both directions.  R_1 is therefore GDECI with sigma -> 0 at the same n, with
    no tuning.
  * Sensitivity: m = 2 and m = 3 with the optimal sequences of Hall, Kay and
    Titterington (1990, Biometrika 77:521-528), which have lower variance than
    R_1 at the cost of a wider span.  They are reported but carry no claim.
  * Added 2026-11-19, after the first run: R_4, the cyclic rank estimator of
    Gamboa, Gremaud, Klein and Lagnoux (2022, Bernoulli 28:2345-2374, Eqs.
    16-17).  On the same ordered ranks z it closes the chain,

        R_4 = 1/(2n) * sum_i (z_{i+1 mod n} - z_i)^2
            = ((n-1)/n) R_1 + (z_n - z_1)^2 / (2n)        (asserted per pair),

    and equals var_n(z) * (1 - xi_n^Sobol) with var_n the divisor-n variance.
    It uses the same tie breaks, the same rule and the same statistics as R_1;
    the report adds how often R_4 and R_1 orient a pair differently.

GDECI.  E(U -> V) < E(V -> U) at the frozen multiplier of bandwidth.json; must
reproduce Table 1(b) (`per_pair.csv:unif_correct`) pair by pair, asserted.

Protocol, identical to Table 1(b) and the smoothness ablation: all 1,899 pairs;
pairs with ties are scored for tie-breaking seeds 0-9 with the same random tie
breaks as `run_smoothness_experiment.py`, and correctness is averaged over seeds.

Reported, for GDECI minus each baseline:
  * accuracies: pooled (1,899), macro over the 12 synthetic suites, Tuebingen
    unweighted and weighted;
  * paired counts at seed 0 (GDECI right / baseline wrong and vice versa) with an
    exact McNemar test, and seed-averaged W:L with an exact sign test;
  * stratified bootstrap 95% CIs (pairs resampled within suites) for the pooled
    and macro differences;
  * an exact sign-flip permutation test over the 12 synthetic suite differences
    (2^12 sign patterns, two-sided) for the macro difference;
  * suites won / lost / tied, and the per-suite table.
The primary result is GDECI vs R_1: macro and pooled difference with bootstrap
CIs, the suite-level permutation p, and McNemar.  For reference only, the
extrapolated intercept B of the smoothness ablation is listed alongside.

Caveat stated in the report whatever the outcome: R_1 has higher variance than a
smoothed estimate, so a gain of GDECI over R_1 combines the population effect of
sigma > 0 with lower estimation variance; m = 2, 3 reduce the second part.

    python run_zero_bandwidth_baseline.py --jobs 8
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.join(ROOT, "loci_dataset_benchmark")
sys.path.insert(0, BENCH_DIR)
sys.path.insert(0, ROOT)

import datasets as D
from bandwidth_config import load_multiplier
from lap_nlogn import kernel_for, rank_grid

FROZEN_M = load_multiplier("rank")
TIE_SEEDS = tuple(range(10))
BOOTSTRAPS = 10000
BOOTSTRAP_SEED = 20270917
# Hall, Kay & Titterington (1990), optimal difference sequences, normalized so
# that sum d = 0 and sum d^2 = 1.
SEQUENCES = {
    "rice": np.array([1.0, -1.0]) / np.sqrt(2.0),
    "hkt2": np.array([0.8090, -0.5000, -0.3090]),
    "hkt3": np.array([0.1942, 0.2809, 0.3832, -0.8582]),
}
PRIMARY = "rice"
CYCLIC = "gamboa"
BASELINES = list(SEQUENCES) + [CYCLIC]
METHODS = ["gdeci"] + BASELINES
LABELS = {"gdeci": "GDECI", "rice": "R_1 (Rice)", "hkt2": "R_2 (HKT)",
          "hkt3": "R_3 (HKT)", "gamboa": "R_4 (Gamboa et al., cyclic)",
          "bayes_B": "B (extrapolated, ablation)"}


def difference_variance(z, d):
    """1/(n-m) * sum_i (sum_k d_k z_{i+k})^2."""
    m = len(d) - 1
    n = len(z)
    comb = sum(d[k] * z[k:n - m + k] for k in range(m + 1))
    return float(np.mean(comb * comb))


def cyclic_variance(z):
    """Gamboa et al. (2022), Eqs. (16)-(17): 1/(2n) * sum_i (z_{N(i)} - z_i)^2
    with the cyclic right neighbour N; equals var_n(z) * (1 - xi_n^Sobol)."""
    return float(0.5 * np.mean((np.roll(z, -1) - z) ** 2))


def check_cyclic(z, r4, r1):
    n = len(z)
    expect = (n - 1) / n * r1 + (z[-1] - z[0]) ** 2 / (2 * n)
    assert abs(r4 - expect) <= 1e-12 * max(1.0, abs(expect)), (r4, expect)


def score_pair(task):
    name, pair_id, cause, effect, weight = task
    cause = np.asarray(cause, float)
    effect = np.asarray(effect, float)
    n = len(cause)
    ties = len(np.unique(cause)) < n or len(np.unique(effect)) < n
    kernel = kernel_for(n, FROZEN_M)
    rows = []
    for seed in (TIE_SEEDS if ties else TIE_SEEDS[:1]):
        rng = np.random.default_rng(seed)
        u = rank_grid(cause, rng)
        v = rank_grid(effect, rng)
        fwd_signal, rev_signal = v[np.argsort(u)], u[np.argsort(v)]
        e = kernel.energy(np.vstack([fwd_signal, rev_signal]))
        row = dict(benchmark=name, pair_id=pair_id, n=n, weight=weight, seed=seed,
                   seed_invariant=not ties,
                   gdeci_fwd=float(e[0]), gdeci_rev=float(e[1]))
        for key, d in SEQUENCES.items():
            row[f"{key}_fwd"] = difference_variance(fwd_signal, d)
            row[f"{key}_rev"] = difference_variance(rev_signal, d)
        for side, z in (("fwd", fwd_signal), ("rev", rev_signal)):
            row[f"{CYCLIC}_{side}"] = cyclic_variance(z)
            check_cyclic(z, row[f"{CYCLIC}_{side}"], row[f"rice_{side}"])
        rows.append(row)
    return rows


def expand_and_score(paths):
    fixed = paths[paths.seed_invariant]
    rest = paths[~paths.seed_invariant]
    seeds = pd.concat([fixed.assign(seed=s) for s in TIE_SEEDS] + [rest],
                      ignore_index=True)
    for key in METHODS:
        seeds[f"{key}_correct"] = (seeds[f"{key}_fwd"] < seeds[f"{key}_rev"]).astype(float)
    return seeds


def pair_means(seeds):
    cols = {f"{k}_correct": "mean" for k in METHODS}
    return (seeds.groupby(["benchmark", "pair_id"], sort=False)
            .agg({**cols, "weight": "first", "n": "first"}).reset_index())


def accuracies(means, col):
    syn = means[means.benchmark.isin(D.SYNTHETIC)]
    tue = means[means.benchmark == "Tuebingen"]
    return {
        "pooled": float(means[col].mean()),
        "macro12": float(syn.groupby("benchmark")[col].mean().mean()),
        "tuebingen": float(tue[col].mean()),
        "tuebingen_weighted": float((tue[col] * tue.weight).sum() / tue.weight.sum()),
    }


def bootstrap(means, a, b, pooled):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    suites = [b_ for b_ in [x[0] for x in D.BENCHMARKS]] if pooled else list(D.SYNTHETIC)
    arrays = [means.loc[means.benchmark == s, [a, b]].to_numpy() for s in suites]

    def agg(samples):
        if pooled:
            return sum(float((x[:, 0] - x[:, 1]).sum()) for x in samples) / \
                sum(len(x) for x in samples)
        return float(np.mean([(x[:, 0] - x[:, 1]).mean() for x in samples]))

    diffs = np.array([agg([x[rng.integers(0, len(x), len(x))] for x in arrays])
                      for _ in range(BOOTSTRAPS)])
    return {"estimate": agg(arrays),
            "ci_95": [float(q) for q in np.percentile(diffs, [2.5, 97.5])]}


def suite_permutation(means, a, b):
    """Exact two-sided sign-flip test over the 12 synthetic suite differences."""
    diffs = np.array([means.loc[means.benchmark == s, a].mean() -
                      means.loc[means.benchmark == s, b].mean() for s in D.SYNTHETIC])
    obs = diffs.mean()
    null = np.array([np.mean(np.array(sg) * diffs)
                     for sg in itertools.product([-1.0, 1.0], repeat=len(diffs))])
    p = float(np.mean(np.abs(null) >= abs(obs) - 1e-15))
    won = int((diffs > 1e-12).sum())
    lost = int((diffs < -1e-12).sum())
    return {"macro_difference": float(obs), "p_two_sided": p,
            "suites_won": won, "suites_lost": lost,
            "suites_tied": len(diffs) - won - lost}


def paired(means, seed0, a, b):
    s_a, s_b = seed0[a].to_numpy() == 1, seed0[b].to_numpy() == 1
    corr, spoil = int((s_a & ~s_b).sum()), int((~s_a & s_b).sum())
    ma, mb = means[a].to_numpy(), means[b].to_numpy()
    w, l = int((ma > mb + 1e-12).sum()), int((mb > ma + 1e-12).sum())
    return {
        "seed0_gdeci_only_correct": corr, "seed0_baseline_only_correct": spoil,
        "seed0_net": corr - spoil,
        "mcnemar_p": float(binomtest(corr, corr + spoil).pvalue) if corr + spoil else 1.0,
        "seed_mean_W": w, "seed_mean_L": l,
        "sign_test_p": float(binomtest(w, w + l).pvalue) if w + l else 1.0,
        "pooled_bootstrap": bootstrap(means, a, b, pooled=True),
        "macro_bootstrap": bootstrap(means, a, b, pooled=False),
        "suite_permutation": suite_permutation(means, a, b),
    }


def orientation_disagreement(seeds, means, a, b):
    """How often two baselines orient a pair differently."""
    ka, kb = f"{a}_correct", f"{b}_correct"
    s0 = seeds[seeds.seed == 0]
    rows = (seeds[ka] != seeds[kb])
    per_suite = {}
    for name, _, _, _ in D.BENCHMARKS:
        sub = s0[s0.benchmark == name]
        per_suite[name] = int((sub[ka] != sub[kb]).sum())
    differ = means[ka] != means[kb]
    return {
        "seed0_pairs_differ": int((s0[ka] != s0[kb]).sum()),
        "seed0_pairs": int(len(s0)),
        "pair_seed_rows_differ": int(rows.sum()), "pair_seed_rows": int(len(rows)),
        "pairs_differ_after_seed_mean": int(differ.sum()),
        "seed0_differ_per_suite": per_suite,
        "seed0_b_only_correct": int(((s0[kb] == 1) & (s0[ka] == 0)).sum()),
        "seed0_a_only_correct": int(((s0[ka] == 1) & (s0[kb] == 0)).sum()),
    }


def crosscheck(means):
    path = os.path.join(BENCH_DIR, "results", "per_pair.csv")
    table = pd.read_csv(path)
    if "m_rank" not in table or table.m_rank.unique().tolist() != [FROZEN_M]:
        return {"skipped": "per_pair.csv was computed at another multiplier"}
    m = means.merge(table[["benchmark", "pair_id", "unif_correct"]],
                    on=["benchmark", "pair_id"], validate="one_to_one")
    mism = int((np.abs(m.gdeci_correct - m.unif_correct) > 1e-12).sum())
    if len(m) == len(means) and mism:
        raise SystemExit(f"GDECI differs from Table 1(b) on {mism} pairs")
    return {"matched_pairs": int(len(m)), "mismatches": mism}


def attach_ablation_B(means):
    path = os.path.join(ROOT, "smoothness_experiment", "results",
                        "smoothness_signal_per_pair.csv")
    if not os.path.exists(path):
        return means, False
    abl = pd.read_csv(path)
    if "frozen_multiplier" in abl and not np.allclose(abl.frozen_multiplier, FROZEN_M):
        return means, False
    abl = abl[["benchmark", "pair_id", "sigma_linear_bayes_correct_mean"]].rename(
        columns={"sigma_linear_bayes_correct_mean": "bayes_B_correct"})
    return means.merge(abl, on=["benchmark", "pair_id"], validate="one_to_one"), True


def disagreement_text(summary):
    d = summary["r4_vs_r1"]
    c = summary["r4_vs_r1_paired"]
    suites = ", ".join(f"{k} {v}" for k, v in d["seed0_differ_per_suite"].items() if v)
    return (f"R_4 and R_1 choose different directions on {d['seed0_pairs_differ']} of "
            f"{d['seed0_pairs']:,} pairs at tie seed 0 ({suites or 'none'}). "
            f"After averaging over tie seeds, {d['pairs_differ_after_seed_mean']} pairs "
            f"have a different score. Among the seed-0 disagreements R_4 alone is right on "
            f"{d['seed0_b_only_correct']} and R_1 alone on {d['seed0_a_only_correct']} "
            f"(McNemar p = {c['mcnemar_p']:.2g}).")


def write_report(summary, per_suite, path):
    acc = summary["accuracies"]
    keys = [k for k in METHODS + ["bayes_B"] if k in acc]
    head = "| | " + " | ".join(LABELS[k] for k in keys) + " |\n|---|" + "---:|" * len(keys)
    acc_rows = "\n".join(
        f"| {lab} | " + " | ".join(f"{acc[k][col]:.3f}" for k in keys) + " |"
        for lab, col in (("pooled, 1,899 pairs", "pooled"), ("macro, 12 synthetic", "macro12"),
                         ("Tuebingen", "tuebingen"), ("Tuebingen, weighted", "tuebingen_weighted")))
    cmp_rows = []
    for k in BASELINES:
        c = summary["comparisons"][k]
        sp = c["suite_permutation"]
        cmp_rows.append(
            f"| {LABELS[k]} | {c['pooled_bootstrap']['estimate']:+.3f} "
            f"[{c['pooled_bootstrap']['ci_95'][0]:+.3f}, {c['pooled_bootstrap']['ci_95'][1]:+.3f}] | "
            f"{c['macro_bootstrap']['estimate']:+.3f} "
            f"[{c['macro_bootstrap']['ci_95'][0]:+.3f}, {c['macro_bootstrap']['ci_95'][1]:+.3f}] | "
            f"{sp['p_two_sided']:.3g} | {sp['suites_won']}/{sp['suites_lost']}/{sp['suites_tied']} | "
            f"{c['seed0_gdeci_only_correct']}:{c['seed0_baseline_only_correct']} "
            f"(p = {c['mcnemar_p']:.2g}) | {c['seed_mean_W']}:{c['seed_mean_L']} "
            f"(p = {c['sign_test_p']:.2g}) |")
    suite_keys = [k for k in keys]
    suite_rows = "\n".join(
        f"| {r['benchmark']} | {r['pairs']} | " +
        " | ".join(f"{r[k]:.3f}" for k in suite_keys) + f" | {r['gdeci'] - r['rice']:+.3f} |"
        for r in per_suite)
    p = summary["comparisons"][PRIMARY]
    text = f"""# GDECI against a bandwidth-free zero-bandwidth baseline

Frozen multiplier `m = {FROZEN_M}`; all {summary['pairs']:,} pairs; tie seeds 0-9 as in
Table 1(b). Cross-check of GDECI against Table 1(b): {summary['crosscheck']}.
The analysis plan is fixed in the docstring of `run_zero_bandwidth_baseline.py`.

The primary baseline R_1 (Rice) is the h -> 0 limit of GDECI's own score at the same n:
it compares `1/(2(n-1)) sum (z_(i+1) - z_i)^2` of the effect sorted by the cause, with no
bandwidth, fit or extrapolation. R_2, R_3 are lower-variance difference estimators
(Hall, Kay & Titterington 1990), reported as sensitivity. R_4 (added 2026-11-19) is the
cyclic rank estimator of Gamboa et al. (2022, Eqs. 16-17): `1/(2n) sum (z_(i+1 mod n) - z_i)^2`
on the same ordered ranks, i.e. R_1 with the chain closed, `((n-1)/n) R_1 + (z_n - z_1)^2/(2n)`.

## Accuracy

{head}
{acc_rows}

## GDECI minus each baseline

| baseline | pooled diff [95% CI] | macro-12 diff [95% CI] | suite perm. p | suites W/L/T | seed-0 discordant (McNemar) | seed-mean W:L (sign test) |
|---|---|---|---:|---:|---|---|
{chr(10).join(cmp_rows)}

Primary result (GDECI vs R_1): macro {p['macro_bootstrap']['estimate']:+.3f}
[{p['macro_bootstrap']['ci_95'][0]:+.3f}, {p['macro_bootstrap']['ci_95'][1]:+.3f}],
pooled {p['pooled_bootstrap']['estimate']:+.3f}
[{p['pooled_bootstrap']['ci_95'][0]:+.3f}, {p['pooled_bootstrap']['ci_95'][1]:+.3f}],
suite-level permutation p = {p['suite_permutation']['p_two_sided']:.3g},
McNemar p = {p['mcnemar_p']:.2g}.

## Per suite (accuracy, mean over tie seeds)

| benchmark | pairs | {' | '.join(LABELS[k] for k in suite_keys)} | GDECI - R_1 |
|---|---:|{'---:|' * len(suite_keys)}---:|
{suite_rows}

## R_4 against R_1: does the endpoint convention matter?

{disagreement_text(summary)}

Caveat. R_1 has a higher variance than a smoothed estimate, so a gain of GDECI over R_1
combines the population effect of sigma > 0 (degree weighting and the smoothness term)
with lower estimation variance. R_2 and R_3 reduce the variance part without any
bandwidth.
"""
    with open(path, "w") as fh:
        fh.write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--output-dir", default=os.path.join(ROOT, "zero_bandwidth_baseline"))
    args = ap.parse_args()
    out = os.path.abspath(args.output_dir)
    os.makedirs(out, exist_ok=True)

    tasks = []
    for name, _, _, _ in D.BENCHMARKS:
        tasks.extend((name, pid, c, e, w) for pid, c, e, w in D.load(name))
    print(f"scoring {len(tasks)} pairs (m = {FROZEN_M})", flush=True)
    if args.jobs > 1:
        from multiprocessing import Pool
        with Pool(args.jobs) as pool:
            chunks = list(pool.imap(score_pair, tasks, chunksize=4))
    else:
        chunks = [score_pair(t) for t in tasks]
    paths = pd.DataFrame([r for ch in chunks for r in ch])
    paths.to_csv(os.path.join(out, "scores_per_seed.csv"), index=False)

    seeds = expand_and_score(paths)
    means = pair_means(seeds)
    cc = crosscheck(means)
    means, has_B = attach_ablation_B(means)
    seed0 = (seeds[seeds.seed == 0].set_index(["benchmark", "pair_id"])
             .loc[list(zip(means.benchmark, means.pair_id))].reset_index())
    means.to_csv(os.path.join(out, "per_pair.csv"), index=False)

    keys = METHODS + (["bayes_B"] if has_B else [])
    summary = {
        "frozen_multiplier": FROZEN_M, "pairs": int(len(means)), "crosscheck": cc,
        "primary": PRIMARY,
        "sequences": {k: v.tolist() for k, v in SEQUENCES.items()},
        "accuracies": {k: accuracies(means, f"{k}_correct") for k in keys},
        "comparisons": {k: paired(means, seed0, "gdeci_correct", f"{k}_correct")
                        for k in BASELINES},
        "r4_vs_r1": orientation_disagreement(seeds, means, "rice", CYCLIC),
        "r4_vs_r1_paired": paired(means, seed0, f"{CYCLIC}_correct", "rice_correct"),
    }
    per_suite = []
    for name, _, _, _ in D.BENCHMARKS:
        sub = means[means.benchmark == name]
        per_suite.append({"benchmark": name, "pairs": int(len(sub)),
                          **{k: float(sub[f"{k}_correct"].mean()) for k in keys}})
    summary["per_suite"] = per_suite
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    write_report(summary, per_suite, os.path.join(out, "REPORT.md"))
    print(open(os.path.join(out, "REPORT.md")).read())


if __name__ == "__main__":
    main()
