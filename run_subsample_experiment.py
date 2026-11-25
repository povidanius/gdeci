"""Does GDECI's advantage depend on the sample size?  Subsampled benchmark pairs.

Analysis plan (fixed before the first run, 2026-11-23; every outcome is reported)
-------------------------------------------------------------------------------
Question.  On smaller samples drawn from the benchmark pairs, is GDECI more accurate
than the difference estimators R1-R4 and than NW(opt)-RECI, and how does this change
from small n to the full benchmark size?

Data.  The 1,899 pairs of Table 1 (loci_dataset_benchmark/datasets.py).  For every
pair and every size n in SIZES with n <= the pair's size, REPS subsamples are drawn
without replacement (generator seeded by (SEED, suite, pair, n, rep)).  Pairs smaller
than n are left out at that size (only Tuebingen pairs; counts are reported).

Methods, unchanged and at their frozen multipliers (no retuning for small n):
    GDECI      lap_nlogn kernel energy, m from bandwidth.json
    R1-R4      run_zero_bandwidth_baseline.difference_variance / cyclic_variance
    NW(opt)    select_nw_bandwidth.nw_loo_mse, m from nw_bandwidth.json
All see the same ranks of each subsample: lap_nlogn.rank_grid, cause then effect,
ties broken at random by the subsample's generator.  Strict rule: an exact score tie
is an error.  A pair's correctness at size n is its mean over the REPS subsamples.

Tests, GDECI against each baseline, two-sided:
  * primary: GDECI vs NW(opt), pooled over all pairs available at each n, exact
    sign test on the pairs whose mean correctness differs; Holm over the 4 sizes;
  * secondary, same test: R1-R4 (Holm over the 4 sizes per baseline); per-suite
    accuracies and sign tests at every size; macro over the 12 synthetic suites and
    Tuebingen (unweighted, weighted) accuracies.
Reference, not part of the Holm family: the full-size result of Table 1 / the
ablation (zero_bandwidth_baseline/per_pair.csv, copula_reci.csv) with the same
sign test.

    python run_subsample_experiment.py --jobs 8        # -> subsample_experiment/
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "loci_dataset_benchmark"))
import datasets as D  # noqa: E402
from bandwidth_config import load_multiplier  # noqa: E402
from lap_nlogn import kernel_for, rank_grid  # noqa: E402
from run_zero_bandwidth_baseline import SEQUENCES, cyclic_variance, difference_variance  # noqa: E402
from select_nw_bandwidth import DEFAULT_PATH as NW_PATH, nw_loo_mse  # noqa: E402

SIZES = (50, 100, 200, 500)
REPS = 10
SEED = 20261123
M_GDECI = load_multiplier("rank")
M_NW = load_multiplier("rank", NW_PATH)
BASELINES = ["nw_opt", "rice", "hkt2", "hkt3", "gamboa"]
METHODS = ["gdeci"] + BASELINES
LABELS = {"gdeci": "GDECI", "nw_opt": "NW(opt)", "rice": "R1", "hkt2": "R2",
          "hkt3": "R3", "gamboa": "R4"}
SUITES = [b[0] for b in D.BENCHMARKS]
OUT = os.path.join(ROOT, "subsample_experiment")


def scores(u, v):
    """(forward, reverse) per method; smaller selects the direction."""
    fwd, rev = v[np.argsort(u)], u[np.argsort(v)]
    e = kernel_for(len(u), M_GDECI).energy(np.vstack([fwd, rev]))
    out = {"gdeci": (float(e[0]), float(e[1])), "nw_opt": nw_loo_mse(u, v, M_NW),
           "gamboa": (cyclic_variance(fwd), cyclic_variance(rev))}
    for k, d in SEQUENCES.items():
        out[k] = (difference_variance(fwd, d), difference_variance(rev, d))
    return out


def score_pair(task):
    suite, pid, cause, effect, weight = task
    rows = []
    for n in SIZES:
        if n > len(cause):
            continue
        acc = {k: 0.0 for k in METHODS}
        for rep in range(REPS):
            rng = np.random.default_rng(np.random.SeedSequence(
                [SEED, SUITES.index(suite), pid, n, rep]))
            idx = rng.choice(len(cause), n, replace=False)
            u, v = rank_grid(cause[idx], rng), rank_grid(effect[idx], rng)
            for k, (f, r) in scores(u, v).items():
                acc[k] += float(f < r)
        rows.append(dict(benchmark=suite, pair_id=pid, n_full=len(cause), weight=weight,
                         n=n, **{f"{k}_correct": acc[k] / REPS for k in METHODS}))
    return rows


def full_size_reference():
    zb = pd.read_csv(os.path.join(ROOT, "zero_bandwidth_baseline", "per_pair.csv"))
    cr = pd.read_csv(os.path.join(ROOT, "loci_dataset_benchmark", "results", "copula_reci.csv"))
    cr = (cr.groupby(["benchmark", "pair_id"], sort=False)[["gdeci_correct", "nw_reci_opt_correct"]]
          .mean().reset_index())
    m = zb.merge(cr, on=["benchmark", "pair_id"], suffixes=("", "_c"), validate="one_to_one")
    assert np.allclose(m.gdeci_correct, m.gdeci_correct_c)
    return m.rename(columns={"nw_reci_opt_correct": "nw_opt_correct", "n": "n_full"}) \
            .assign(n="full")[["benchmark", "pair_id", "n_full", "weight", "n"] +
                              [f"{k}_correct" for k in METHODS]]


def sign_test(g, r):
    w, l = int((g > r + 1e-12).sum()), int((r > g + 1e-12).sum())
    return w, l, (float(binomtest(w, w + l).pvalue) if w + l else 1.0)


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def summarize(df):
    out = {}
    for n, sub in df.groupby("n", sort=False):
        syn = sub[sub.benchmark.isin(D.SYNTHETIC)]
        tue = sub[sub.benchmark == "Tuebingen"]
        out[str(n)] = {
            "pairs": int(len(sub)), "tuebingen_pairs": int(len(tue)),
            "accuracy": {k: {
                "pooled": float(sub[f"{k}_correct"].mean()),
                "macro12": float(syn.groupby("benchmark")[f"{k}_correct"].mean().mean()),
                "tuebingen": float(tue[f"{k}_correct"].mean()),
                "tuebingen_weighted": float(np.average(tue[f"{k}_correct"], weights=tue.weight)),
            } for k in METHODS},
            "vs": {k: dict(zip(("W", "L", "p"), sign_test(sub.gdeci_correct.to_numpy(),
                                                         sub[f"{k}_correct"].to_numpy())))
                   for k in BASELINES},
            "per_suite": {s: {**{k: float(x[f"{k}_correct"].mean()) for k in METHODS},
                              "pairs": int(len(x)),
                              "vs_nw": dict(zip(("W", "L", "p"),
                                                sign_test(x.gdeci_correct.to_numpy(),
                                                          x.nw_opt_correct.to_numpy())))}
                          for s, x in sub.groupby("benchmark", sort=False)},
        }
    for k in BASELINES:
        ps = [out[str(n)]["vs"][k]["p"] for n in SIZES]
        for n, ph in zip(SIZES, holm(ps)):
            out[str(n)]["vs"][k]["p_holm4"] = float(ph)
    return out


def report(s):
    keys = [str(n) for n in SIZES] + ["full"]
    L = ["# GDECI on subsampled benchmark pairs", "",
         f"Sizes {SIZES}, {REPS} subsamples per pair and size, frozen multipliers "
         f"(GDECI m = {M_GDECI}, NW(opt) m = {M_NW}). Plan: docstring of "
         "`run_subsample_experiment.py`. `full` = Table 1 sizes (reference, not in the "
         "Holm family). Sign test: pairs on which one method's mean correctness is higher.", "",
         "## Pooled accuracy", "",
         "| n | pairs | " + " | ".join(LABELS[k] for k in METHODS) + " |",
         "|---|---:|" + "---:|" * len(METHODS)]
    for n in keys:
        r = s[n]
        L.append(f"| {n} | {r['pairs']} | " +
                 " | ".join(f"{r['accuracy'][k]['pooled']:.3f}" for k in METHODS) + " |")
    for lab, col in (("Macro, 12 synthetic suites", "macro12"), ("Tuebingen", "tuebingen"),
                     ("Tuebingen, weighted", "tuebingen_weighted")):
        L += ["", f"## {lab}", "", "| n | " + " | ".join(LABELS[k] for k in METHODS) + " |",
              "|---|" + "---:|" * len(METHODS)]
        for n in keys:
            r = s[n]
            extra = f" ({r['tuebingen_pairs']} pairs)" if col.startswith("tue") else ""
            L.append(f"| {n}{extra} | " +
                     " | ".join(f"{r['accuracy'][k][col]:.3f}" for k in METHODS) + " |")
    L += ["", "## GDECI vs each baseline, pooled (W:L, sign-test p; Holm over the 4 sizes)", "",
          "| n | " + " | ".join(LABELS[k] for k in BASELINES) + " |",
          "|---|" + "---|" * len(BASELINES)]
    for n in keys:
        cells = []
        for k in BASELINES:
            v = s[n]["vs"][k]
            h = f", Holm {v['p_holm4']:.2g}" if "p_holm4" in v else ""
            cells.append(f"{v['W']}:{v['L']} (p = {v['p']:.2g}{h})")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L += ["", "## Per suite: GDECI / NW(opt) accuracy (GDECI:NW W:L)", "",
          "| suite | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for suite in SUITES:
        cells = []
        for n in keys:
            ps = s[n]["per_suite"].get(suite)
            cells.append("—" if ps is None else
                         f"{ps['gdeci']:.2f} / {ps['nw_opt']:.2f} ({ps['vs_nw']['W']}:{ps['vs_nw']['L']})")
        L.append(f"| {suite} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    tasks = [(s, pid, c, e, w) for s in SUITES for pid, c, e, w in D.load(s)]
    print(f"{len(tasks)} pairs loaded ({time.time() - t0:.0f}s)", flush=True)
    if args.jobs > 1:
        from multiprocessing import Pool
        with Pool(args.jobs) as pool:
            chunks = list(pool.imap_unordered(score_pair, tasks, chunksize=4))
    else:
        chunks = [score_pair(t) for t in tasks]
    df = pd.DataFrame([r for ch in chunks for r in ch])
    df = df.sort_values(["n", "benchmark", "pair_id"]).reset_index(drop=True)
    df.to_csv(os.path.join(OUT, "per_pair.csv"), index=False)
    full = full_size_reference()
    s = summarize(pd.concat([df, full], ignore_index=True))
    s["design"] = {"sizes": SIZES, "reps": REPS, "seed": SEED,
                   "m_gdeci": M_GDECI, "m_nw": M_NW}
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(s, fh, indent=1)
    text = report(s)
    with open(os.path.join(OUT, "REPORT.md"), "w") as fh:
        fh.write(text)
    print(text)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
