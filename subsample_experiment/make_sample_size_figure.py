"""Figure: orientation accuracy against sample size, per benchmark, for GDECI and the
7 baselines of Table tab:zero-bw-suites, with that table's significance markers.

Layout: the 12 synthetic suites in a 3 x 4 grid; bottom row: Tuebingen, Tuebingen
weighted, pooled over all pairs, and the legend.

Sizes: subsamples of n = 100, 200, 500 (subsample_experiment/per_pair_n{n}_all_methods.csv,
written by make_subsample_table.py: 10 subsamples per pair, frozen multipliers) and the
full benchmark pairs ("full": n = 1,000-1,500 synthetic, 94-16,382 Tuebingen;
zero_bandwidth_baseline/per_pair.csv + copula_reci.csv, exactly the data of the paper's
table).

Markers on each baseline point, with the meaning of the table's markers, from
paired_tests.markers (tests of the per-pair accuracy differences; at full size they
coincide with the table's sign tests), computed separately at every n: 16 two-sided
tests per baseline, Holm.  The pair is the unit of analysis: a pair's value at size n
is the mean correctness over its 10 subsamples, never 10 separate observations.
    filled down-triangle   GDECI more accurate, p_Holm < 0.05
    open down-triangle     GDECI more accurate, p < 0.05 before correction only
    filled / open up-triangle   the same in favour of the baseline
    small dot              p >= 0.05
Outputs besides the figure:
  sample_size_accuracy.csv     every plotted value and p-value (also the macro rows)
  sample_size_differences.csv  GDECI minus each baseline, pooled and macro, with
                               stratified-bootstrap 95% CIs, at every n
  sample_size_common_pairs.csv sensitivity: Tuebingen and pooled accuracy on the pairs
                               present at every n (N >= 500), so that the curves over n
                               are not confounded by pairs dropping out.

    python subsample_experiment/make_sample_size_figure.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "loci_dataset_benchmark"),
                os.path.join(ROOT, "zero_bandwidth_baseline"), HERE]
import datasets as D  # noqa: E402
import make_suites_table as T  # noqa: E402
import paired_tests as PT  # noqa: E402

SIZES = [100, 200, 500, "full"]
# (column, label, colour, linestyle): categorical slots of the validated palette in
# fixed order; GDECI takes slot 1 and is drawn heavier.
METHODS = [
    ("gdeci_correct", "GDECI", "#2a78d6", "-"),
    ("rice_correct", "$R_1$", "#eb6834", (0, (3, 1.5))),
    ("hkt2_correct", "$R_2$", "#1baf7a", (0, (3, 1.5))),
    ("hkt3_correct", "$R_3$", "#eda100", (0, (3, 1.5))),
    ("gamboa_correct", "$R_4$", "#e87ba4", (0, (3, 1.5))),
    ("reci_correct", "MON", "#008300", "-"),
    ("reci_poly_correct", "POLY", "#6250d6", "-"),
    ("nw_reci_opt_correct", "NW(opt)", "#e34948", "-"),
]
SYN = list(D.SYNTHETIC)
ROWS = SYN + ["Tuebingen", T.WEIGHTED, T.POOLED, T.MACRO]       # all go to the CSV
PLOTTED = SYN + ["Tuebingen", T.WEIGHTED, T.POOLED]
TITLES = {"Tuebingen": "Tübingen", T.WEIGHTED: "Tübingen, weighted", T.POOLED: "Pooled"}
INK, MUTED, GRID = "#2b2b2a", "#6b6a64", "#ecebe6"


def load(n):
    if n == "full":
        return T.load()
    path = os.path.join(HERE, f"per_pair_n{n}_all_methods.csv")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}: run make_subsample_table.py --n {n}")
    return pd.read_csv(path)


def subset(m, row):
    if row == T.POOLED:
        return m
    if row == T.MACRO:
        return m[m.benchmark.isin(SYN)]
    return m[m.benchmark == ("Tuebingen" if row == T.WEIGHTED else row)]


def accuracy(m, row, col):
    x = subset(m, row)
    if row == T.MACRO:
        return x.groupby("benchmark")[col].mean().mean()
    if row == T.WEIGHTED:
        return np.average(x[col], weights=x.weight)
    return x[col].mean()


def collect():
    rows = []
    for n in SIZES:
        m = load(n)
        _, pvals = PT.markers(m)
        for row in ROWS:
            pairs = len(subset(m, row))
            for col, label, _, _ in METHODS:
                p, ph, d = pvals.get((row, col), (np.nan, np.nan, 0.0))
                rows.append(dict(n=str(n), panel=row, method=label.strip("$").replace("_", ""),
                                 column=col, pairs=pairs, accuracy=accuracy(m, row, col),
                                 p=p, p_holm=ph, direction=float(np.sign(d))))
    return pd.DataFrame(rows)


def marker_style(r, colour):
    """(marker, facecolour, size) for the table's significance marker."""
    if not np.isfinite(r.p) or r.p >= 0.05:
        return "o", colour, 2.6
    return ("^" if r.direction < 0 else "v"), (colour if r.p_holm < 0.05 else "white"), 5.2


def figure(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.size": 6.5, "font.family": "DejaVu Sans", "axes.linewidth": 0.5,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.labelsize": 6, "ytick.labelsize": 6})
    x = np.arange(len(SIZES))
    dodge = dict(zip([c for c, *_ in METHODS[1:]], np.linspace(-0.16, 0.16, len(METHODS) - 1)))
    dodge["gdeci_correct"] = 0.0

    fig, axes = plt.subplots(4, 4, figsize=(7.0, 7.6))
    for ax, row in zip(list(axes[:3].flat) + list(axes[3, :3]), PLOTTED):
        sub = df[df.panel == row]
        for col, label, colour, ls in METHODS[::-1]:          # GDECI drawn last
            s = sub[sub.column == col].set_index("n").loc[[str(n) for n in SIZES]]
            gd = col == "gdeci_correct"
            xs = x + dodge[col]
            ax.plot(xs, s.accuracy, ls=ls, color=colour, lw=1.5 if gd else 0.8,
                    zorder=5 if gd else 3, solid_capstyle="round", dash_capstyle="round")
            for xi, (_, r) in zip(xs, s.iterrows()):
                if gd:
                    ax.plot(xi, r.accuracy, "o", ms=3.4, color=colour, mec="white",
                            mew=0.5, zorder=6)
                    continue
                mk, fc, ms = marker_style(r, colour)
                hollow = fc == "white"
                ax.plot(xi, r.accuracy, mk, ms=ms, mfc=fc, mec=colour if hollow else "white",
                        mew=0.8 if hollow else 0.3, zorder=4)
        pairs = sub[sub.column == "gdeci_correct"].set_index("n").pairs
        sizes = sorted(set(pairs))
        count = (f"{sizes[0]} pairs" if len(sizes) == 1 else
                 "/".join(f"{pairs[str(n)]:,}" for n in SIZES) + " pairs")
        ax.set_title(TITLES.get(row, row), fontsize=7, loc="left", color=INK, pad=3)
        # pair counts where they fit; Tuebingen weighted has the same pairs as Tuebingen,
        # and the pooled counts (1,898/1,877/1,843/1,899) are given in the caption
        if row not in (T.WEIGHTED, T.POOLED):
            ax.set_title(count, fontsize=5.3, loc="right", color=MUTED, pad=3.5)
        lo, hi = sub.accuracy.min(), sub.accuracy.max()
        pad = max(0.02, 0.06 * (hi - lo))
        ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad) if hi < 0.995 else 1.012)
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlim(-0.35, len(SIZES) - 0.65)
        ax.set_xticks(x)
        ax.set_xticklabels(["100", "200", "500", "full"])
        ax.tick_params(pad=1.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy", fontsize=6.5, labelpad=2)
    for ax in list(axes[3, :3]) + [axes[2, 3]]:
        ax.set_xlabel("sample size $n$", fontsize=6.5, labelpad=1)

    # legend in the free slot of the bottom row
    lax = axes[3, 3]
    lax.axis("off")
    method_handles = [Line2D([], [], color=c, ls=ls, lw=1.5 if lab == "GDECI" else 0.9,
                             marker="o" if lab == "GDECI" else None, ms=3.4, mec="white",
                             mew=0.5, label=lab) for _, lab, c, ls in METHODS]
    sig = [Line2D([], [], ls="", marker="v", ms=5.2, mfc=MUTED, mec="white", mew=0.3,
                  label="GDECI better, $p_{\\mathrm{Holm}}<0.05$"),
           Line2D([], [], ls="", marker="v", ms=5.2, mfc="white", mec=MUTED, mew=0.8,
                  label="GDECI better, $p<0.05$ uncorrected")]
    worse = df[(df.direction < 0) & (df.p < 0.05) & df.panel.isin(PLOTTED)]
    if (worse.p_holm < 0.05).any():
        sig.append(Line2D([], [], ls="", marker="^", ms=5.2, mfc=MUTED, mec="white", mew=0.3,
                          label="baseline better, $p_{\\mathrm{Holm}}<0.05$"))
    if (worse.p_holm >= 0.05).any():
        sig.append(Line2D([], [], ls="", marker="^", ms=5.2, mfc="white", mec=MUTED, mew=0.8,
                          label="baseline better, $p<0.05$ uncorrected"))
    sig.append(Line2D([], [], ls="", marker="o", ms=2.6, mfc=MUTED, mec=MUTED,
                      label="$p\\geq0.05$"))
    leg1 = lax.legend(handles=method_handles, loc="upper left", ncol=2, frameon=False,
                      fontsize=6, handlelength=2.2, columnspacing=0.9, labelspacing=0.35,
                      handletextpad=0.4, bbox_to_anchor=(-0.02, 0.93), borderaxespad=0)
    lax.add_artist(leg1)
    lax.legend(handles=sig, loc="upper left", ncol=1, frameon=False, fontsize=6,
               handletextpad=0.3, labelspacing=0.35, bbox_to_anchor=(-0.02, 0.42),
               borderaxespad=0)
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"accuracy_vs_sample_size.{ext}"), dpi=300)
    plt.close(fig)


def differences():
    rows = []
    for n in SIZES:
        m = load(n)
        suites = [s for s in T.SUITES if (m.benchmark == s).any()]
        for col, label, _, _ in METHODS[1:]:
            ci = PT.bootstrap_ci(m, col, suites)
            for agg, (est, lo, hi) in ci.items():
                rows.append(dict(n=str(n), method=label.strip("$").replace("_", ""),
                                 aggregate=agg, gdeci_minus_baseline=est, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def common_pairs():
    frames = {n: load(n) for n in SIZES}
    keys = set.intersection(*[set(zip(f.benchmark, f.pair_id)) for f in frames.values()])
    rows = []
    for n, m in frames.items():
        m = m[[k in keys for k in zip(m.benchmark, m.pair_id)]]
        for row in ("Tuebingen", T.WEIGHTED, T.POOLED):
            rows.append(dict(n=str(n), panel=row, pairs=len(subset(m, row)),
                             **{lab.strip("$").replace("_", ""): accuracy(m, row, c)
                                for c, lab, _, _ in METHODS}))
    return pd.DataFrame(rows)


def main():
    diffs = differences()
    diffs.to_csv(os.path.join(HERE, "sample_size_differences.csv"), index=False)
    common = common_pairs()
    common.to_csv(os.path.join(HERE, "sample_size_common_pairs.csv"), index=False)
    print(diffs[diffs.method == "NW(opt)"].round(4).to_string(index=False))
    print(common.round(3).to_string(index=False))
    df = collect()
    df.to_csv(os.path.join(HERE, "sample_size_accuracy.csv"), index=False)
    figure(df)
    up = df[(df.direction < 0) & (df.p < 0.05)]
    print("cells where a baseline is more accurate at p < 0.05:")
    print(up[["n", "panel", "method", "accuracy", "p", "p_holm"]].to_string(index=False)
          if len(up) else "  none")
    print("wrote", os.path.join(HERE, "accuracy_vs_sample_size.pdf"))


if __name__ == "__main__":
    main()
