"""Table tab:zero-bw-suites, all 8 methods, on the subsamples of size n of
run_subsample_experiment.py (default n = 100).

The subsamples are redrawn with exactly the generators of run_subsample_experiment.py
(same seed, same draw order), so GDECI, NW(opt) and R1-R4 must reproduce
subsample_experiment/per_pair.csv pair by pair (asserted).  MON and POLY are added on
the same ranks exactly as copula_reci.py runs them: cdt RECI(degree=3) and a fresh
RECIPoly per call, correct when the score is positive.  A pair's correctness is its
mean over the subsamples.  Significance markers: paired_tests.markers (tests of the
per-pair accuracy differences, 16 two-sided tests per baseline, Holm); at full size
these coincide with the sign tests of make_suites_table.py.  Scores are reused from
per_pair_n{n}_all_methods.csv when it exists (--rescore recomputes them).

    python subsample_experiment/make_subsample_table.py --n 100 --jobs 8
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "loci_dataset_benchmark"),
                os.path.join(ROOT, "zero_bandwidth_baseline"), HERE]
import datasets as D  # noqa: E402
import make_suites_table as T  # noqa: E402
import paired_tests as PT  # noqa: E402
import run_subsample_experiment as S  # noqa: E402
from lap_nlogn import rank_grid  # noqa: E402
from run_reci import closed_form_mse  # noqa: E402,F401  (forces the gelsy driver)
from run_reci_poly import RECIPoly  # noqa: E402
from cdt.causality.pairwise import RECI  # noqa: E402

NAMES = {"gdeci": "gdeci_correct", "rice": "rice_correct", "hkt2": "hkt2_correct",
         "hkt3": "hkt3_correct", "gamboa": "gamboa_correct", "nw_opt": "nw_reci_opt_correct"}


def score_pair(task):
    suite, pid, cause, effect, weight, n = task
    if n > len(cause):
        return None
    reci = RECI(degree=3)
    acc = {c: 0.0 for c in list(NAMES.values()) + ["reci_correct", "reci_poly_correct"]}
    for rep in range(S.REPS):
        rng = np.random.default_rng(np.random.SeedSequence(
            [S.SEED, S.SUITES.index(suite), pid, n, rep]))
        idx = rng.choice(len(cause), n, replace=False)
        u, v = rank_grid(cause[idx], rng), rank_grid(effect[idx], rng)
        for k, (f, r) in S.scores(u, v).items():
            acc[NAMES[k]] += float(f < r)
        acc["reci_correct"] += float(float(reci.predict_proba((u, v))) > 0)
        acc["reci_poly_correct"] += float(float(RECIPoly().predict_proba((u, v))) > 0)
    return dict(benchmark=suite, pair_id=pid, weight=weight,
                **{c: a / S.REPS for c, a in acc.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--rescore", action="store_true")
    args = ap.parse_args()
    assert args.n in S.SIZES
    csv = os.path.join(HERE, f"per_pair_n{args.n}_all_methods.csv")
    if os.path.exists(csv) and not args.rescore:
        build(pd.read_csv(csv), args.n)
        return
    tasks = [(s, pid, c, e, w, args.n) for s in S.SUITES for pid, c, e, w in D.load(s)]
    if args.jobs > 1:
        from multiprocessing import Pool
        with Pool(args.jobs) as pool:
            rows = pool.map(score_pair, tasks, chunksize=4)
    else:
        rows = [score_pair(t) for t in tasks]
    m = pd.DataFrame([r for r in rows if r is not None])
    m.to_csv(csv, index=False)

    ref = pd.read_csv(os.path.join(HERE, "per_pair.csv"))
    ref = ref[ref.n == args.n][["benchmark", "pair_id"] + [f"{k}_correct" for k in NAMES]]
    ref = ref.rename(columns={f"{k}_correct": f"ref_{k}" for k in NAMES})
    ref = ref.merge(m, on=["benchmark", "pair_id"], validate="one_to_one")
    assert len(ref) == len(m)
    for k, c in NAMES.items():
        assert np.allclose(ref[f"ref_{k}"], ref[c]), k
    print(f"{len(m)} pairs; GDECI, NW(opt), R1-R4 match per_pair.csv at n = {args.n}")
    build(m, args.n)


def tex_p(p):
    if p >= 0.001:
        return f"{p:.3f}"
    mant, ex = f"{p:.1e}".split("e")
    return rf"{mant}\times10^{{{int(ex)}}}"


def build(m, n_sub):
    class _A:                                    # keeps the code below unchanged
        n = n_sub
    args = _A()
    mark, pvals = PT.markers(m)
    syn = m[m.benchmark.isin(D.SYNTHETIC)]
    tue = m[m.benchmark == "Tuebingen"]
    header = T.HEADER.replace(
        r"\caption{Copula-scale orientation accuracy for GDECI. Pooled accuracy weights all" "\n"
        r"1,899 pairs equally.",
        rf"\caption{{Copula-scale orientation accuracy on random subsamples of size "
        rf"$n={args.n}$ ({S.REPS} per pair, drawn without replacement; frozen multipliers). "
        rf"A pair's accuracy is the fraction of its subsamples oriented correctly. Pooled "
        rf"accuracy weights all {len(m):,} pairs equally.").replace(
        "per pair across seeds", "per pair across subsamples").replace(
        "use an exact sign test\non which method is correct more often per pair across "
        "subsamples, excluding\nties.",
        "use a paired sign-flip permutation test of the accuracy difference ($2\\cdot10^5$ "
        "random sign flips of the per-pair differences, studentized statistic).").replace(
        r"\label{tab:zero-bw-suites}", rf"\label{{tab:zero-bw-suites-n{args.n}}}")
    labels = {"rice_correct": "$R_1$", "hkt2_correct": "$R_2$", "hkt3_correct": "$R_3$",
              "gamboa_correct": "$R_4$", "reci_correct": "MON", "reci_poly_correct": "POLY",
              "nw_reci_opt_correct": "NW(opt)"}
    k, v = min(((k, v) for k, v in pvals.items() if v[2] < 0), key=lambda kv: kv[1][0])
    where = k[0].replace("Tuebingen", r'T\"ubingen')
    old = "the smallest unadjusted $p$ was $0.052$ (NW(opt) on Cha).}"
    assert old in header
    sentence = (f"the smallest unadjusted $p$ was ${v[0]:.3f}$ ({labels[k[1]]} on {where}).}}"
                if v[0] >= 0.05 else
                f"the smallest unadjusted $p$ was ${tex_p(v[0])}$ ({labels[k[1]]} on {where}); "
                r"open/filled upward triangles mark such cases.}")
    header = header.replace(old, sentence)
    lines = [header]
    order = [x for x in T.SUITES if x != "Tuebingen"] + [T.POOLED, T.MACRO, "Tuebingen", T.WEIGHTED]
    for s in order:
        if s == T.POOLED:
            lines.append(r"\midrule")
            n, acc = f"{len(m):,}".replace(",", "{,}"), (lambda c: m[c].mean())
        elif s == T.MACRO:
            n = f"{len(syn):,}".replace(",", "{,}")
            acc = lambda c: syn.groupby("benchmark")[c].mean().mean()  # noqa: E731
        elif s == T.WEIGHTED:
            n, acc = str(len(tue)), (lambda c: np.average(tue[c], weights=tue.weight))
        else:
            x = m[m.benchmark == s]
            n, acc = str(len(x)), (lambda c, x=x: x[c].mean())
        label = s.replace("Tuebingen", r'T\"ubingen')
        cells = [f'{acc("gdeci_correct"):.3f}'] + [f"{acc(c):.3f}{mark[(s, c)]}" for c in T.COLS]
        lines.append(f"{label} & {n} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out = os.path.join(HERE, f"suites_table_n{args.n}.tex")
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    k, v = min(((k, v) for k, v in pvals.items() if v[2] < 0), key=lambda kv: kv[1][0])
    print(f"wrote {out}; smallest p favouring a baseline: {v[0]:.3g} ({k[1]} on {k[0]})")
    print(open(out).read())


if __name__ == "__main__":
    main()
