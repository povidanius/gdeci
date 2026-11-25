"""Theory-driven stress test: GDECI vs NW(opt)-RECI where Proposition 2 says they differ.

Prediction tested
-----------------
For bounded monotone location-scale mechanisms (Proposition 2),

    Q_sigma(V->U) - Q_sigma(U->V) = (1 + sigma sqrt(2/pi)) (Es - Er)
                                    + sigma / sqrt(2 pi) * (nu_r(0) + nu_r(1)) + o(sigma),

so GDECI still selects the causal direction when the causal conditional variance Er
exceeds the anticausal Es by less than about sigma (nu_r(0) + nu_r(1)) / sqrt(2 pi).
A pure conditional-variance criterion (RECI on the copula scale) has no such
first-order boundary term and errs as soon as Er > Es.  The test therefore sweeps a
family of mechanisms through Er - Es = 0 and asks whether GDECI keeps choosing the
causal direction over a range of Er > Es in which NW(opt)-RECI does not.

Mechanisms (all satisfy the assumptions of Proposition 2)
--------------------------------------------------------
    X ~ 0.9 * TN(0, 0.3; [-1, 1]) + 0.1 * U[-1, 1]
    N ~ t   * TN(0, 0.3; [-1, 1]) + (1 - t) * U[-1, 1]        (eta = 1)
    Y = X + (1 + ls * X) N
TN is a truncated normal, so both densities are C^1 and strictly positive on their
closed supports; f(x) = x and g(x) = 1 + ls x give f' - eta |g'| = 1 - ls > 0.
Primary family ls = 0 (additive); replication family ls = 0.5 (heteroscedastic).
The noise-shape weight t moves Er - Es from about +0.005 (t = 0) through zero.

Design (fixed before any finite-sample pair was scored)
-------------------------------------------------------
Methods, at their frozen bandwidths (no retuning):
    GDECI       m = 0.1821  (bandwidth.json)
    NW(opt)     m = 0.2531  (nw_bandwidth.json), leave-one-out NW-RECI on ranks
    NW(G-sigma) NW-RECI at GDECI's sigma (secondary: same bandwidth, different score)
    Rice        difference-based E Var estimate (secondary: the sigma -> 0 limit)
Grid: t in T_GRID, n in {1000, 5000, 20000}, 500 independent pairs per cell, both families.

Stage 1 (population, n = 200,000, 8 replicates per t): Er - Es (Rice), the GDECI
and NW(opt) score differences, and the first-order prediction of Proposition 2 with
nu_r(0), nu_r(1) computed directly.  The *predicted zone* is the set of t where the
population GDECI difference is > 2 SE above zero and the population NW(opt)
difference is > 2 SE below zero, i.e. GDECI correct and NW(opt) wrong.
Stage 2 (finite samples): accuracies per (family, t, n) with Wilson intervals.

Primary hypothesis: in the predicted zone of the primary family, pooled over its t
values and the three n, GDECI is correct more often than NW(opt) (exact two-sided
McNemar test on paired decisions).  Secondary, reported without selection: the same
per n (the advantage is expected to grow with n), the replication family, NW(G-sigma),
Rice, and every t outside the zone -- including t >= 0.7, where both criteria are
correct in population and NW(opt) has the larger population margin, so NW(opt) may
be more accurate there.

    python boundary_stress_test/run_boundary_stress_test.py --jobs 8
    python boundary_stress_test/run_boundary_stress_test.py --report-only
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from bandwidth_config import load_multiplier
from lap_nlogn import grid_sigma, kernel_for, rank_grid
from select_nw_bandwidth import DEFAULT_PATH as NW_PATH, nw_loo_mse

M_GDECI = load_multiplier("rank")
M_NW = load_multiplier("rank", NW_PATH)
FAMILIES = {"additive": 0.0, "heteroscedastic": 0.5}
PRIMARY_FAMILY = "additive"
T_GRID = (0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0)
NS = (1000, 5000, 20000)
PAIRS = 500
POP_N, POP_REPS = 200_000, 8
WX, SD, ETA = 0.9, 0.3, 1.0
METHODS = ("gdeci", "nw_opt", "nw_gs", "rice")
LABELS = {"gdeci": "GDECI", "nw_opt": "NW(opt)", "nw_gs": "NW(G-sigma)", "rice": "Rice"}
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def truncnorm(rng, k, sd, lim):
    out = np.empty(0)
    while len(out) < k:
        z = rng.normal(0.0, sd, 2 * k + 16)
        out = np.concatenate([out, z[np.abs(z) <= lim]])
    return out[:k]


def mixture(rng, k, w, sd, lim):
    x = rng.uniform(-lim, lim, k)
    pick = rng.random(k) < w
    x[pick] = truncnorm(rng, int(pick.sum()), sd * lim, lim)
    return x


def sample(t, ls, n, rng):
    x = mixture(rng, n, WX, SD, 1.0)
    noise = mixture(rng, n, t, SD, ETA)
    return x, x + (1.0 + ls * x) * noise


def pair_rng(family, ti, n, rep):
    fam = list(FAMILIES).index(family)
    return np.random.default_rng(np.random.SeedSequence([20261111, fam, ti, n, rep]))


# --------------------------------------------------------------------------- #
# scores: (forward, reverse); smaller = selected
# --------------------------------------------------------------------------- #
def rice(z):
    return float(np.mean(np.diff(z) ** 2) / 2.0)


def scores(x, y):
    u, v = rank_grid(x), rank_grid(y)
    fwd_sig, rev_sig = v[np.argsort(u)], u[np.argsort(v)]
    K = kernel_for(len(u), M_GDECI)
    e = K.energy(np.vstack([fwd_sig, rev_sig])) / K.mass
    return {"gdeci": (float(e[0]), float(e[1])),
            "nw_opt": nw_loo_mse(u, v, M_NW),
            "nw_gs": nw_loo_mse(u, v, M_GDECI),
            "rice": (rice(fwd_sig), rice(rev_sig))}


# --------------------------------------------------------------------------- #
# stage 1: population
# --------------------------------------------------------------------------- #
def endpoint_nu(t, ls, rng, k=2_000_000):
    """nu_r(0) + nu_r(1) = Var(F_Y(Y) | X = -1) + Var(F_Y(Y) | X = 1)."""
    _, y = sample(t, ls, k, rng)
    ys = np.sort(y)
    noise = mixture(rng, k, t, SD, ETA)
    tot = 0.0
    for x0 in (-1.0, 1.0):
        fy = np.searchsorted(ys, x0 + (1.0 + ls * x0) * noise) / len(ys)
        tot += float(fy.var())
    return tot


def population_task(task):
    family, ti = task
    ls, t = FAMILIES[family], T_GRID[ti]
    rows = []
    for rep in range(POP_REPS):
        rng = np.random.default_rng(np.random.SeedSequence([777, list(FAMILIES).index(family), ti, rep]))
        x, y = sample(t, ls, POP_N, rng)
        s = scores(x, y)
        rows.append({k: s[k][1] - s[k][0] for k in METHODS})     # reverse - forward
    nu = endpoint_nu(t, ls, np.random.default_rng([999, ti, list(FAMILIES).index(family)]))
    df = pd.DataFrame(rows)
    sig = grid_sigma(POP_N, M_GDECI)
    er_minus_es = -df.rice.mean()
    pred = (1 + sig * np.sqrt(2 / np.pi)) * (-er_minus_es) + sig / np.sqrt(2 * np.pi) * nu
    out = dict(family=family, t=t, er_minus_es=er_minus_es, er_minus_es_se=df.rice.sem(),
               nu_endpoints=nu, sigma=sig, prop2_first_order=pred)
    for k in METHODS:
        out[f"{k}_margin"] = df[k].mean()
        out[f"{k}_margin_se"] = df[k].sem()
    return out


# --------------------------------------------------------------------------- #
# stage 2: finite samples
# --------------------------------------------------------------------------- #
def finite_task(task):
    family, ti, n, rep = task
    x, y = sample(T_GRID[ti], FAMILIES[family], n, pair_rng(family, ti, n, rep))
    s = scores(x, y)
    row = dict(family=family, t=T_GRID[ti], n=n, rep=rep)
    for k in METHODS:
        f, r = s[k]
        row[f"{k}_correct"] = float(f < r)
        row[f"{k}_margin"] = r - f
    return row


def pool_map(fn, tasks, jobs, label):
    t0, out = time.time(), []
    from multiprocessing import Pool
    with Pool(jobs) as pool:
        for k, r in enumerate(pool.imap_unordered(fn, tasks, chunksize=8), 1):
            out.append(r)
            if k % max(1, len(tasks) // 10) == 0 or k == len(tasks):
                print(f"  {label}: {k}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    return out


# --------------------------------------------------------------------------- #
# analysis
# --------------------------------------------------------------------------- #
def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(df, a, b):
    x, y = df[f"{a}_correct"].to_numpy() == 1, df[f"{b}_correct"].to_numpy() == 1
    w, l = int((x & ~y).sum()), int((~x & y).sum())
    return {"a_only": w, "b_only": l,
            "p": float(binomtest(w, w + l).pvalue) if w + l else 1.0,
            "acc_a": float(x.mean()), "acc_b": float(y.mean()), "pairs": int(len(df))}


def zone(pop, family):
    p = pop[pop.family == family]
    ok = (p.gdeci_margin > 2 * p.gdeci_margin_se) & (p.nw_opt_margin < -2 * p.nw_opt_margin_se)
    return sorted(p.t[ok].tolist())


def analyse(pop, fin):
    summary = {"multipliers": {"gdeci": M_GDECI, "nw_opt": M_NW},
               "zones": {f: zone(pop, f) for f in FAMILIES}, "tests": {}}
    for f in FAMILIES:
        z = summary["zones"][f]
        sub = fin[(fin.family == f) & fin.t.isin(z)]
        if len(sub):
            summary["tests"][f"{f}/zone/all_n/gdeci_vs_nw_opt"] = mcnemar(sub, "gdeci", "nw_opt")
            for n in NS:
                summary["tests"][f"{f}/zone/n={n}/gdeci_vs_nw_opt"] = mcnemar(sub[sub.n == n], "gdeci", "nw_opt")
            summary["tests"][f"{f}/zone/all_n/gdeci_vs_nw_gs"] = mcnemar(sub, "gdeci", "nw_gs")
            summary["tests"][f"{f}/zone/all_n/gdeci_vs_rice"] = mcnemar(sub, "gdeci", "rice")
        out = fin[(fin.family == f) & ~fin.t.isin(z)]
        for name, part in (("below_zone", out[out.t < (min(z) if z else 9)]),
                           ("above_zone", out[out.t > (max(z) if z else -9)])):
            if len(part):
                summary["tests"][f"{f}/{name}/all_n/gdeci_vs_nw_opt"] = mcnemar(part, "gdeci", "nw_opt")
        summary["tests"][f"{f}/all_t/all_n/gdeci_vs_nw_opt"] = mcnemar(fin[fin.family == f], "gdeci", "nw_opt")
    cells = (fin.groupby(["family", "t", "n"])[[f"{k}_correct" for k in METHODS]]
             .mean().reset_index())
    return summary, cells


def crossing(p, col):
    """Linear interpolation of the first t where the margin turns positive."""
    tt, mm = p.t.to_numpy(), p[col].to_numpy()
    for i in range(len(tt) - 1):
        if mm[i] <= 0 < mm[i + 1]:
            return float(tt[i] + (tt[i + 1] - tt[i]) * (-mm[i]) / (mm[i + 1] - mm[i]))
    return float("nan")


def figures(pop, cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    colors = {"gdeci": "#1b9e77", "nw_opt": "#d95f02", "nw_gs": "#7570b3", "rice": "#666666"}
    for f in FAMILIES:
        fig, axes = plt.subplots(1, 1 + len(NS), figsize=(4.2 * (1 + len(NS)), 3.6))
        p = pop[pop.family == f]
        ax = axes[0]
        for k in ("gdeci", "nw_opt", "rice"):
            ax.plot(p.t, p[f"{k}_margin"] * 1e3, "o-", ms=3, color=colors[k], label=LABELS[k])
        ax.plot(p.t, p.prop2_first_order * 1e3, "--", color=colors["gdeci"], lw=1,
                label="Prop. 2, first order")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("noise shape t")
        ax.set_ylabel("population margin x 1e3 (> 0: causal)")
        ax.set_title(f"{f}: population (n = {POP_N:,})", fontsize=9)
        ax.legend(fontsize=7)
        z = zone(pop, f)
        for a in axes:
            if z:
                a.axvspan(min(z) - 0.025, max(z) + 0.025, color="#1b9e77", alpha=0.08, lw=0)
        for ax, n in zip(axes[1:], NS):
            c = cells[(cells.family == f) & (cells.n == n)]
            for k in METHODS:
                ax.plot(c.t, c[f"{k}_correct"], "o-", ms=3, color=colors[k], label=LABELS[k])
            ax.axhline(0.5, color="k", lw=0.6)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("noise shape t")
            ax.set_ylabel("accuracy")
            ax.set_title(f"{f}: n = {n:,}, {PAIRS} pairs per t", fontsize=9)
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(FIG, f"stress_{f}.{ext}"), dpi=200)
        plt.close(fig)


def fmt_p(p):
    return f"{p:.2g}" if p < 0.001 else f"{p:.3f}"


def write_report(summary, pop, cells, path):
    L = ["# Boundary stress test: GDECI vs NW(opt)-RECI", "",
         "Design and hypotheses are fixed in the docstring of `run_boundary_stress_test.py`.",
         f"GDECI m = {M_GDECI}, NW(opt) m = {M_NW} (both frozen, tuned on the CDT pairs).", "",
         "## Stage 1: population (n = 200,000, 8 replicates)", ""]
    for f in FAMILIES:
        p = pop[pop.family == f]
        L += [f"### {f} (ls = {FAMILIES[f]})", "",
              "| t | Er - Es | GDECI margin | Prop. 2 first order | NW(opt) margin | NW(G-sigma) margin | nu_r(0)+nu_r(1) |",
              "|---|---|---|---|---|---|---|"]
        for _, r in p.iterrows():
            L.append(f"| {r.t:.2f} | {r.er_minus_es:+.5f} | {r.gdeci_margin:+.5f} | "
                     f"{r.prop2_first_order:+.5f} | {r.nw_opt_margin:+.5f} | {r.nw_gs_margin:+.5f} | "
                     f"{r.nu_endpoints:.4f} |")
        L += ["", f"Margins are reverse minus forward score (positive = causal direction chosen). "
              f"Sign change in t: GDECI {crossing(p, 'gdeci_margin'):.3f}, NW(opt) "
              f"{crossing(p, 'nw_opt_margin'):.3f}, NW(G-sigma) {crossing(p, 'nw_gs_margin'):.3f}, "
              f"Rice (Er = Es) {crossing(p, 'rice_margin'):.3f}.  "
              f"Predicted zone (GDECI correct, NW(opt) wrong): t in {summary['zones'][f]}.", ""]
    L += ["## Stage 2: finite-sample accuracy", ""]
    for f in FAMILIES:
        c = cells[cells.family == f]
        L += [f"### {f}", "", "| t | n | GDECI | NW(opt) | NW(G-sigma) | Rice |", "|---|---|---|---|---|---|"]
        z = summary["zones"][f]
        for _, r in c.iterrows():
            mark = " *" if r.t in z else ""
            L.append(f"| {r.t:.2f}{mark} | {int(r.n)} | {r.gdeci_correct:.3f} | {r.nw_opt_correct:.3f} | "
                     f"{r.nw_gs_correct:.3f} | {r.rice_correct:.3f} |")
        L += ["", "\\* t in the predicted zone.", ""]
    L += ["## Paired tests (exact McNemar)", "",
          "| comparison | pairs | acc A | acc B | A only : B only | p |", "|---|---|---|---|---|---|"]
    for k, r in summary["tests"].items():
        L.append(f"| {k} | {r['pairs']} | {r['acc_a']:.3f} | {r['acc_b']:.3f} | "
                 f"{r['a_only']}:{r['b_only']} | {fmt_p(r['p'])} |")
    L += ["", f"Primary test: `{PRIMARY_FAMILY}/zone/all_n/gdeci_vs_nw_opt`.", "",
          "Figures: `figures/stress_additive.pdf`, `figures/stress_heteroscedastic.pdf`.", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    pop_path, fin_path = os.path.join(RES, "population.csv"), os.path.join(RES, "finite_sample.csv")
    if not args.report_only:
        t0 = time.time()
        pop = pd.DataFrame(pool_map(population_task,
                                    [(f, i) for f in FAMILIES for i in range(len(T_GRID))],
                                    args.jobs, "population"))
        pop = pop.sort_values(["family", "t"]).reset_index(drop=True)
        pop.to_csv(pop_path, index=False)
        print("zones:", {f: zone(pop, f) for f in FAMILIES}, flush=True)
        tasks = [(f, i, n, r) for f in FAMILIES for i in range(len(T_GRID)) for n in NS
                 for r in range(PAIRS)]
        fin = pd.DataFrame(pool_map(finite_task, tasks, args.jobs, "finite samples"))
        fin = fin.sort_values(["family", "t", "n", "rep"]).reset_index(drop=True)
        fin.to_csv(fin_path, index=False)
        print(f"done in {time.time() - t0:.0f}s", flush=True)
    pop, fin = pd.read_csv(pop_path), pd.read_csv(fin_path)
    summary, cells = analyse(pop, fin)
    cells.to_csv(os.path.join(RES, "accuracy_cells.csv"), index=False)
    with open(os.path.join(HERE, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    figures(pop, cells)
    write_report(summary, pop, cells, os.path.join(HERE, "REPORT.md"))
    print(open(os.path.join(HERE, "REPORT.md")).read())


if __name__ == "__main__":
    main()
