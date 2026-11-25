# Task: make the GDECI bandwidth multiplier independent of the benchmark data

This repository (GDECI, bivariate causal discovery) currently hardcodes two
bandwidth multipliers, which were selected with an older estimator:
`0.07362` (rank transform, T_unif) and `0.05535` (standardization, T_std).
Paper §5.3 says the multipliers are "selected by maximizing accuracy in 300
cause-effect pairs, generated independently via CDT, and disjoint from every
benchmark reported here". Implement exactly that, and make every script read the
multipliers from one JSON file instead of hardcoding them.

The repository should be at commit `fdbd873` (or an equivalent tree) with no
`select_bandwidth.py`, `bandwidth_config.py` or `bandwidth.json`. Check this
first. If those files already exist, or `0.07362` no longer appears in
`lap_nlogn.py`, stop and report what you found instead of continuing.

## Steps

1. **Add the two new files** below, verbatim, at the repository root:
   `bandwidth_config.py` (the loader) and `select_bandwidth.py` (the selection).

2. **Apply the patch** below to the nine tracked files: save it to a file outside
   the repository, run `git apply --check` on it, then `git apply`. If it does not
   apply cleanly, make the equivalent edits by hand, following this summary:
   - `lap_nlogn.py`: `--m` defaults to `None`, resolved after argument parsing to
     `load_multiplier('rank')`.
   - `laplacian_causality.py`: `--scales` defaults to `None`, resolved to
     `(load_multiplier('rank'),)` when `--preprocess rank` is given, and to
     `(load_multiplier('std'),)` otherwise.
   - `loci_dataset_benchmark/run_benchmark.py`: `M_STD = load_multiplier('std')`,
     `M_RANK = load_multiplier('rank')`; each output row gets `m_std` and `m_rank`
     columns; update the docstring.
   - `make_benchmark_figures.py`: `M_RANK = load_multiplier('rank')`, imported
     after the `sys.path` inserts.
   - `run_orientation_flip_test.py`: `FROZEN_M = load_multiplier('rank')`; add
     `PUBLISHED_AT_M = LEGACY_MULTIPLIERS['rank']`. The published-accuracy checks
     (0.776 / 0.677) are enforced only when `FROZEN_M == PUBLISHED_AT_M`.
     Otherwise they are recorded with `expected: None`, `passed: None` and a
     "skipped" note, and they do not count as a problem. The report line comes
     from a new `published_line(checks)` helper.
   - `reproduce_orientation_flip_test.sh`: in the embedded Python, the two
     published-accuracy `require(...)` calls run only under the same condition,
     and the final "validated" message says which case applied.
   - `run_smoothness_experiment.py`: `FROZEN_M = load_multiplier('rank')`. The
     comparison with `per_pair.csv` is skipped (recorded as `{"skipped": reason}`)
     unless that file's `m_rank` column equals `FROZEN_M`; a file with no such
     column counts as computed at the legacy value. The comparison with
     `ablation_v2` is skipped unless `FROZEN_M` equals the legacy rank value. The
     report lists skipped checks.
   - `README.md`: add a row for `select_bandwidth.py` to the scripts table.
   - `run_nlogn.txt`: the note on the frozen multiplier now points to
     `bandwidth.json`.

3. **Check that no hardcoded multiplier is left.** Run
   `grep -rn "0\.07362\|0\.05535" --include=*.py --include=*.sh . | grep -v "^./loci/\|^./qpe_cd/"`.
   It must match only `LEGACY_MULTIPLIERS` in `bandwidth_config.py`.

4. **Generate `bandwidth.json`** with `python select_bandwidth.py --jobs <cores-1>`.
   It takes about 15 minutes on 8 cores and needs `cdt` (0.6.0), `torch`, `scipy`,
   `scikit-learn` and `pandas`. It must not read `loci/data/` or `pairs/`.
   The reference run produced the result below, with python 3.9.25, numpy 2.0.2,
   scipy 1.13.1, torch 2.8.0, scikit-learn 1.6.1 and cdt 0.6.0:
   ```
   rank  m = 0.1821   accuracy 0.807  (legacy m = 0.07362: 0.747)
   std   m = 1.238    accuracy 0.673  (legacy m = 0.05535: 0.540)
   ```
   Generation is seeded per pair, so the output does not depend on `--jobs`.
   Different library versions (especially numpy, scikit-learn and torch, through
   CDT's random draws) can produce different pairs and so a slightly different
   `m`. If your values differ, do **not** edit the JSON or change the seed to
   match. Report your versions and your values next to the reference ones.

5. **Verify the wiring:**
   - Run `python -c "import sys; sys.path.insert(0,'loci_dataset_benchmark'); import run_benchmark, make_benchmark_figures, run_orientation_flip_test as o, run_smoothness_experiment as s; print(run_benchmark.M_STD, run_benchmark.M_RANK, make_benchmark_figures.M_RANK, o.FROZEN_M, s.FROZEN_M)"`
     (with `MPLBACKEND=Agg`). It must print the JSON values.
   - `bash -n reproduce_orientation_flip_test.sh` must pass.
   - `python lap_nlogn.py --bench 1000` must run.
   - `GDECI_BANDWIDTH_JSON=/nonexistent python -c "from bandwidth_config import load_multiplier; load_multiplier()"`
     must raise a clear `FileNotFoundError`.
   - If `pairs/` is present, run `python laplacian_causality.py --preprocess rank`
     and check that the header shows `sigma_k = [<rank m>]`.

## Constraints

- Do not commit, and do not rerun the benchmark experiments. The committed
  per-pair results, tables and figures still reflect the old multipliers; the
  user will regenerate them.
- Do not leave `__pycache__/` or other test artefacts in the working tree.
- At the end, report: the files added and modified, the selected multipliers with
  accuracies and their within-1pp ranges (read from `bandwidth.json` →
  `selection`), the library versions, and anything that differed from these
  instructions.

## File: `bandwidth_config.py`

````python
"""The frozen GDECI bandwidth multipliers, read from bandwidth.json.

`select_bandwidth.py` writes bandwidth.json once, from synthetic Causal Discovery
Toolbox pairs that share nothing with the benchmarks; every other script reads
the multipliers from here instead of carrying its own copy:

    from bandwidth_config import load_multiplier
    M_RANK = load_multiplier('rank')     # GDECI, rank transform T_unif
    M_STD = load_multiplier('std')       # GDECI^std_avg, standardization T_std

Set GDECI_BANDWIDTH_JSON to read a different file, e.g. for a sensitivity run.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, 'bandwidth.json')
KINDS = ('rank', 'std')

# The multipliers of the earlier selection, which the per-pair results committed
# before bandwidth.json existed were computed with.  Only used to decide whether
# such a stale result file may still be compared against; never used to score.
LEGACY_MULTIPLIERS = {'rank': 0.07362, 'std': 0.05535}


def bandwidth_path():
    return os.environ.get('GDECI_BANDWIDTH_JSON') or DEFAULT_PATH


def load_bandwidth(path=None):
    """The whole bandwidth.json record."""
    path = path or bandwidth_path()
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'{path} not found; run `python select_bandwidth.py` to create it')
    with open(path) as fh:
        return json.load(fh)


def load_multiplier(kind='rank', path=None):
    """The frozen multiplier m for 'rank' (T_unif) or 'std' (T_std) marginals."""
    if kind not in KINDS:
        raise ValueError(f'kind must be one of {KINDS}, got {kind!r}')
    return float(load_bandwidth(path)['multipliers'][kind])
````

## File: `select_bandwidth.py`

````python
"""Select the GDECI bandwidth multipliers and freeze them in bandwidth.json.

As in Section 5.3 of the paper, the multiplier m of

    sigma = m * median_{i<j} |z_i - z_j|

is chosen by maximizing orientation accuracy on 300 cause-effect pairs generated
with the Causal Discovery Toolbox (CDT), independently of every benchmark the
paper reports.  Nothing here reads loci/data/ or pairs/: the pairs are drawn
fresh from `cdt.data.CausalPairGenerator` under a fixed seed, so the selected
multipliers depend on no data used in the experiments.

Two multipliers are selected, one per preprocessing of Table 1:

    rank   GDECI          rank transform T_unif, ties broken at random and the
                          decision averaged over TIE_SEEDS (as in Table 1(b));
                          scored with lap_nlogn.score
    std    GDECI^std_avg  standardization T_std, median bandwidth per pair and
                          direction; scored with laplacian_causality's dense
                          _energy_and_mass, exactly as run_benchmark.py does

Selection.  Accuracy is evaluated on a log-spaced grid of multipliers and the
maximizer is taken.  Accuracy over a finite set of pairs is piecewise constant
in m, so the maximum is often attained on a run of neighbouring grid points;
the middle point of the longest such run is chosen.  The full accuracy curves
are stored next to the result, so the sensitivity of the score to m can be
inspected without rerunning anything.

    python select_bandwidth.py                     # writes bandwidth.json
    python select_bandwidth.py --jobs 4 --save-pairs selection_pairs.npz

Runtime: about 15 minutes on eight cores, almost all of it in the dense
standardized score; generation takes about a minute.
"""
import os

# One thread per worker: the work is parallel across pairs already.
for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import datetime
import json
import platform
import random
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from bandwidth_config import DEFAULT_PATH, LEGACY_MULTIPLIERS

MECHANISMS = ('linear', 'polynomial', 'sigmoid_add', 'sigmoid_mix',
              'gp_add', 'gp_mix', 'nn')
# Tie-breaking seeds for the rank transform, the same as run_benchmark.py and
# run_nlogn.sh.
TIE_SEEDS = tuple(range(10))
MAX_ATTEMPTS = 20


# --------------------------------------------------------------------------- #
# pair generation
# --------------------------------------------------------------------------- #
def _seed_everything(seed, index, attempt):
    """Seed every generator CDT draws from, from (seed, pair index, attempt)."""
    import torch
    words = np.random.SeedSequence([seed, index, attempt]).generate_state(3)
    random.seed(int(words[0]))
    np.random.seed(int(words[1]))
    torch.manual_seed(int(words[2]))


def _valid(v):
    return np.all(np.isfinite(v)) and len(np.unique(v)) > 1


def generate_pair(task):
    """(index, mechanism, cause, effect, attempt) for one CDT pair.

    Each pair has its own seed, so the set does not depend on the number of
    workers or the order in which they finish.  A draw with a non-finite or
    constant variable is replaced by the next attempt of the same pair.
    """
    index, mechanism, npoints, seed = task
    import torch
    from cdt.data import CausalPairGenerator
    torch.set_num_threads(1)
    for attempt in range(MAX_ATTEMPTS):
        _seed_everything(seed, index, attempt)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            data, labels = CausalPairGenerator(mechanism).generate(1, npoints=npoints)
        a = np.asarray(data.A[0], float)
        b = np.asarray(data.B[0], float)
        # CDT presents the pair in random order: label +1 means A -> B.
        cause, effect = (a, b) if int(labels.label[0]) == 1 else (b, a)
        if _valid(cause) and _valid(effect):
            return index, mechanism, cause, effect, attempt
    raise RuntimeError(f'pair {index} ({mechanism}): no valid draw in {MAX_ATTEMPTS} attempts')


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def _has_ties(v):
    return len(np.unique(v)) < len(v)


def _standardize(v):
    """As run_benchmark.standardize."""
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v - v.mean()


def rank_accuracy(cause, effect, ms):
    """Per-multiplier fraction of tie seeds on which GDECI picks cause -> effect."""
    from lap_nlogn import score
    seeds = TIE_SEEDS if (_has_ties(cause) or _has_ties(effect)) else TIE_SEEDS[:1]
    return np.array([np.mean([score(cause, effect, m, np.random.default_rng(s))[2]
                              for s in seeds]) for m in ms])


def std_accuracy(cause, effect, ms):
    """Per-multiplier 0/1 decision of GDECI^std_avg, as in run_benchmark.py."""
    import torch
    from laplacian_causality import _energy_and_mass, mean_distance, median_bandwidth

    def bandwidth(t):
        s = median_bandwidth(t)
        return s if s > 0 else mean_distance(t)

    X = torch.as_tensor(_standardize(cause), dtype=torch.float64).reshape(-1, 1)
    Y = torch.as_tensor(_standardize(effect), dtype=torch.float64).reshape(-1, 1)
    bx, by = bandwidth(X), bandwidth(Y)
    out = []
    for m in ms:
        ef, mf = _energy_and_mass(X, Y, [m * bx])
        eb, mb = _energy_and_mass(Y, X, [m * by])
        out.append(float(ef / mf < eb / mb))
    return np.array(out)


def score_pair(task):
    index, cause, effect, ms = task
    import torch
    torch.set_num_threads(1)
    return index, rank_accuracy(cause, effect, ms), std_accuracy(cause, effect, ms)


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
def make_grid(lo, hi, points):
    """Log-spaced multipliers, rounded to four significant digits."""
    grid = np.array([float(f'{v:.4g}') for v in np.geomspace(lo, hi, points)])
    if len(np.unique(grid)) != len(grid):
        raise ValueError('grid too fine for four significant digits')
    return grid


def select(grid, acc):
    """Index of the middle point of the longest run of grid maximizers."""
    hit = np.isclose(acc, acc.max(), rtol=0, atol=1e-12)
    runs, start = [], None
    for i, h in enumerate(np.append(hit, False)):
        if h and start is None:
            start = i
        elif not h and start is not None:
            runs.append((start, i))
            start = None
    s, e = max(runs, key=lambda r: r[1] - r[0])          # first longest run
    return s + (e - s - 1) // 2, (s, e - 1)


def near_optimal_range(grid, acc, tol):
    """Smallest and largest grid multiplier with accuracy within tol of the max."""
    ok = grid[acc >= acc.max() - tol]
    return [float(ok.min()), float(ok.max())]


def run_pool(fn, tasks, jobs, label):
    t0 = time.time()
    out = []
    if jobs > 1:
        from multiprocessing import Pool
        with Pool(jobs) as pool:
            for k, r in enumerate(pool.imap_unordered(fn, tasks), 1):
                out.append(r)
                if k % 25 == 0 or k == len(tasks):
                    print(f'  {label}: {k}/{len(tasks)} ({time.time() - t0:.0f}s)',
                          flush=True)
    else:
        for k, t in enumerate(tasks, 1):
            out.append(fn(t))
            if k % 25 == 0 or k == len(tasks):
                print(f'  {label}: {k}/{len(tasks)} ({time.time() - t0:.0f}s)', flush=True)
    return sorted(out, key=lambda r: r[0])


def versions():
    import cdt
    import scipy
    import torch
    return {'python': platform.python_version(), 'numpy': np.__version__,
            'scipy': scipy.__version__, 'torch': torch.__version__,
            'cdt': cdt.__version__}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--n-pairs', type=int, default=300)
    ap.add_argument('--npoints', type=int, default=1000,
                    help='observations per generated pair')
    ap.add_argument('--seed', type=int, default=0, help='generation seed')
    ap.add_argument('--grid-min', type=float, default=0.005)
    ap.add_argument('--grid-max', type=float, default=2.0)
    ap.add_argument('--grid-points', type=int, default=201)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--out', default=DEFAULT_PATH)
    ap.add_argument('--save-pairs', metavar='NPZ', default=None,
                    help='also store the generated pairs, for inspection')
    args = ap.parse_args()

    grid = make_grid(args.grid_min, args.grid_max, args.grid_points)
    # The legacy multipliers are scored for reference only; they are not candidates.
    legacy = np.array(sorted(set(LEGACY_MULTIPLIERS.values())))
    ms = np.concatenate([grid, legacy])

    mechs = [MECHANISMS[i % len(MECHANISMS)] for i in range(args.n_pairs)]
    print(f'generating {args.n_pairs} CDT pairs (n={args.npoints}, seed={args.seed}, '
          f'jobs={args.jobs})', flush=True)
    pairs = run_pool(generate_pair,
                     [(i, mechs[i], args.npoints, args.seed) for i in range(args.n_pairs)],
                     args.jobs, 'generated')
    if args.save_pairs:
        np.savez_compressed(args.save_pairs,
                            cause=np.stack([p[2] for p in pairs]),
                            effect=np.stack([p[3] for p in pairs]),
                            mechanism=np.array([p[1] for p in pairs]))
        print('wrote', args.save_pairs)

    print(f'scoring at {len(grid)} multipliers in [{grid[0]}, {grid[-1]}]', flush=True)
    scored = run_pool(score_pair, [(p[0], p[2], p[3], ms) for p in pairs],
                      args.jobs, 'scored')
    acc = {'rank': np.stack([s[1] for s in scored]),          # pairs x multipliers
           'std': np.stack([s[2] for s in scored])}

    mech_arr = np.array([p[1] for p in pairs])
    multipliers, details = {}, {}
    for kind, per_pair in acc.items():
        curve = per_pair[:, :len(grid)].mean(axis=0)
        i, (s, e) = select(grid, curve)
        multipliers[kind] = float(grid[i])
        details[kind] = {
            'accuracy': float(curve[i]),
            'maximizing_run': [float(grid[s]), float(grid[e])],
            'within_1pp': near_optimal_range(grid, curve, 0.01),
            'within_2pp': near_optimal_range(grid, curve, 0.02),
            'accuracy_by_mechanism': {
                mk: float(per_pair[mech_arr == mk, i].mean()) for mk in MECHANISMS},
            'legacy_multiplier': LEGACY_MULTIPLIERS[kind],
            'accuracy_at_legacy_multiplier': float(
                per_pair[:, len(grid) + int(np.where(legacy == LEGACY_MULTIPLIERS[kind])[0][0])]
                .mean()),
        }

    record = {
        'multipliers': multipliers,
        'description': (
            'Frozen GDECI bandwidth multipliers m, sigma = m * median_{i<j}|z_i - z_j|. '
            '"rank": rank transform T_unif (GDECI); "std": standardization T_std '
            '(GDECI^std_avg). Selected by maximizing orientation accuracy on synthetic '
            'CDT pairs disjoint from every benchmark; written by select_bandwidth.py.'),
        'selection': {
            'criterion': 'orientation accuracy (strict: ties in the score count as '
                         'errors); rank: averaged over tie seeds for pairs with ties',
            'tie_rule': 'middle grid point of the longest run of grid maximizers',
            **details,
        },
        'data': {
            'generator': 'cdt.data.CausalPairGenerator, default noise (normal_noise, '
                         'noise_coeff=0.4), default cause (gmm_cause), rescale=True',
            'mechanisms': {mk: int((mech_arr == mk).sum()) for mk in MECHANISMS},
            'n_pairs': args.n_pairs,
            'npoints': args.npoints,
            'seed': args.seed,
            'seeding': 'per pair: SeedSequence([seed, pair index, attempt]) seeds '
                       'random, numpy.random and torch',
            'redrawn_pairs': int(sum(p[4] > 0 for p in pairs)),
            'pairs_with_ties': int(sum(_has_ties(p[2]) or _has_ties(p[3]) for p in pairs)),
            'tie_seeds': list(TIE_SEEDS),
        },
        'grid': {
            'm': grid.tolist(),
            'accuracy_rank': acc['rank'][:, :len(grid)].mean(axis=0).round(6).tolist(),
            'accuracy_std': acc['std'][:, :len(grid)].mean(axis=0).round(6).tolist(),
        },
        'created': datetime.date.today().isoformat(),
        'software': versions(),
    }
    with open(args.out, 'w') as fh:
        json.dump(record, fh, indent=1)
        fh.write('\n')

    print()
    for kind in ('rank', 'std'):
        d = details[kind]
        print(f'{kind:4s}  m = {multipliers[kind]:<8g} accuracy {d["accuracy"]:.3f}  '
              f'maximizers {d["maximizing_run"]}  within 1pp {d["within_1pp"]}  '
              f'(legacy m = {d["legacy_multiplier"]}: {d["accuracy_at_legacy_multiplier"]:.3f})')
    print('wrote', args.out)


if __name__ == '__main__':
    main()
````

## Patch for the nine tracked files

````diff
diff --git a/README.md b/README.md
index b8048cc..1ad28c6 100644
--- a/README.md
+++ b/README.md
@@ -88,6 +88,7 @@ root with the dependencies installed.
 
 | script | what it does |
 |---|---|
+| `select_bandwidth.py` | selects the bandwidth multipliers `m` (rank-transform and standardized) by maximizing accuracy on 300 fresh Causal Discovery Toolbox pairs, disjoint from every benchmark, and freezes them in `bandwidth.json` together with the full accuracy-vs-`m` curves (~15 min on eight cores, needs `cdt`).  Every other script reads `m` from `bandwidth.json` (via `bandwidth_config.py`; `GDECI_BANDWIDTH_JSON` points them at another file) |
 | `run_laplacian_direct_estimator.sh` | direct `O(n^2)` estimator over all 1899 pairs, the three columns of Table (b) used in the paper; `--summary` reprints the table from the committed per-pair scores.  ~20 min on eight CPU cores, ~10 min on a GPU |
 | `run_nlogn.sh` | fast `O(n log n)` estimator over the same pairs x 10 seeds, `--quick` for a single seed (~1 min), `--scaling` also times `n = 1e3 .. 1e6`.  Experimental, not used in the paper |
 | `reproduce_main_table.sh` | rebuilds Table 1 (both panels) as LaTeX from the per-pair outputs; the test-compile is skipped in the container, which carries no `pdflatex` |
diff --git a/lap_nlogn.py b/lap_nlogn.py
index 0d210ed..cb80998 100644
--- a/lap_nlogn.py
+++ b/lap_nlogn.py
@@ -280,8 +280,9 @@ def verify(m, n_pairs, max_n=4000):
 
 def main():
     ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
-    ap.add_argument('--m', type=float, default=0.07362,
-                    help='frozen bandwidth multiplier (default: the frozen value)')
+    ap.add_argument('--m', type=float, default=None,
+                    help='bandwidth multiplier (default: the frozen rank-transform '
+                         'value from bandwidth.json)')
     ap.add_argument('--seeds', default='0', help='comma-separated tie-breaking seeds')
     ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
     ap.add_argument('--out', default='results_nlogn.csv')
@@ -290,6 +291,9 @@ def main():
     ap.add_argument('--bench', type=int, metavar='N', default=0,
                     help='time a single pair of size N and exit')
     args = ap.parse_args()
+    if args.m is None:
+        from bandwidth_config import load_multiplier
+        args.m = load_multiplier('rank')
 
     if args.verify:
         sys.exit(0 if verify(args.m, args.verify) else 1)
diff --git a/laplacian_causality.py b/laplacian_causality.py
index eba18b3..1a69f0f 100644
--- a/laplacian_causality.py
+++ b/laplacian_causality.py
@@ -242,17 +242,22 @@ def main():
                          'how several scales would be combined, which no '
                          'reported experiment does.')
     ap.add_argument('--score', default='raw', choices=['raw', 'rayleigh'])
-    ap.add_argument('--scales', default='0.05535',
+    ap.add_argument('--scales', default=None,
                     help='comma-separated multipliers of the median bandwidth. '
                          'Every reported experiment uses a SINGLE scale; the '
-                         'default is the frozen multiplier for standardized '
-                         'marginals (0.07362 is the one for rank-transformed '
-                         'ones). Passing several is supported but is not a '
-                         'configuration any published number comes from.')
+                         'default is the frozen multiplier from bandwidth.json, '
+                         'the rank-transform one with --preprocess rank and the '
+                         'standardized-marginal one otherwise. Passing several '
+                         'is supported but is not a configuration any published '
+                         'number comes from.')
     args = ap.parse_args()
 
     device = torch.device(args.device)
-    scales = tuple(float(t) for t in args.scales.split(','))
+    if args.scales is None:
+        from bandwidth_config import load_multiplier
+        scales = (load_multiplier('rank' if args.preprocess == 'rank' else 'std'),)
+    else:
+        scales = tuple(float(t) for t in args.scales.split(','))
     pairs = load_tuebingen(args.folder, args.protocol)
 
     correct, w_correct, w_total = 0, 0.0, 0.0
diff --git a/loci_dataset_benchmark/run_benchmark.py b/loci_dataset_benchmark/run_benchmark.py
index 3660a87..2fdcc7f 100644
--- a/loci_dataset_benchmark/run_benchmark.py
+++ b/loci_dataset_benchmark/run_benchmark.py
@@ -12,11 +12,10 @@ depends on y only through the differences y_i - y_j, so L 1 = 0 and the decision
 is invariant to negating either variable.
 
 A single Gaussian bandwidth is used everywhere; no multi-scale kernel and no
-aggregation.  The multiplier is the one frozen in the paper, selected on 300
-Causal Discovery Toolbox pairs disjoint from every benchmark here:
-
-    m = 0.05535   under standardization
-    m = 0.07362   under the rank transform
+aggregation.  The multipliers are the frozen ones in ../bandwidth.json, selected
+by ../select_bandwidth.py on 300 Causal Discovery Toolbox pairs disjoint from
+every benchmark here: one under standardization, one under the rank transform.
+Both are recorded in every output row (columns m_std, m_rank).
 
 Under the rank transform, ties are broken at random and the Lap^unif decision is
 averaged over the fixed seeds TIE_SEEDS (column `unif_correct`), exactly as in
@@ -37,11 +36,12 @@ from scipy.stats import rankdata
 sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
 from laplacian_causality import _energy_and_mass, median_bandwidth, mean_distance
 from lap_nlogn import rank_grid
+from bandwidth_config import load_multiplier
 
 import datasets as D
 
-M_STD = 0.05535        # frozen multiplier, standardized marginals
-M_RANK = 0.07362       # frozen multiplier, rank transform
+M_STD = load_multiplier('std')       # frozen multiplier, standardized marginals
+M_RANK = load_multiplier('rank')     # frozen multiplier, rank transform
 # Tie-breaking seeds for the rank transform, the same as run_nlogn.sh.  Fixed in
 # advance, not selected on accuracy.
 TIE_SEEDS = tuple(range(10))
@@ -126,6 +126,7 @@ def main():
             rf, nf, rb, nb = both_directions(xr, yr, M_RANK)
             rows.append(dict(
                 benchmark=name, pair_id=pid, n=len(cause), weight=weight,
+                m_std=M_STD, m_rank=M_RANK,
                 E_std_fwd=ef, M_std_fwd=mf, E_std_bwd=eb, M_std_bwd=mb,
                 E_unif_fwd=rf, M_unif_fwd=nf, E_unif_bwd=rb, M_unif_bwd=nb,
                 unif_correct=unif_over_seeds(cause, effect, M_RANK),
diff --git a/make_benchmark_figures.py b/make_benchmark_figures.py
index 45ef49b..c288091 100755
--- a/make_benchmark_figures.py
+++ b/make_benchmark_figures.py
@@ -88,7 +88,9 @@ sys.path.insert(0, os.path.join(HERE, 'loci'))
 sys.path.insert(0, os.path.join(HERE, 'qpe_cd'))
 sys.path.insert(0, os.path.join(HERE, 'loci_dataset_benchmark'))
 
-M_RANK = 0.07362                 # frozen multiplier, rank transform
+from bandwidth_config import load_multiplier
+
+M_RANK = load_multiplier('rank')  # frozen multiplier, rank transform
 SCRATCH = os.environ.get('TMPDIR') or '/tmp'      # where pairs are handed to R
 SIZES = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000,
          100000, 200000, 500000, 1000000]
diff --git a/reproduce_orientation_flip_test.sh b/reproduce_orientation_flip_test.sh
index b43cde2..08ba651 100755
--- a/reproduce_orientation_flip_test.sh
+++ b/reproduce_orientation_flip_test.sh
@@ -235,10 +235,13 @@ require(np.isfinite(rows[[c for c in columns if not c.startswith("dec_")]]
 
 checks = summary["sanity_checks"]
 require(checks["all_passed"], "the stored summary records a failed sanity check")
-require(round(checks["published_macro12"]["value"], 3) == experiment.PUBLISHED_MACRO12,
-        "the summary does not reproduce the published macro-12 accuracy")
-require(round(checks["published_tuebingen"]["value"], 3) == experiment.PUBLISHED_TUEBINGEN,
-        "the summary does not reproduce the published Tuebingen accuracy")
+# The published accuracies were computed at experiment.PUBLISHED_AT_M; with any
+# other multiplier in bandwidth.json there is nothing to reproduce.
+if experiment.FROZEN_M == experiment.PUBLISHED_AT_M:
+    require(round(checks["published_macro12"]["value"], 3) == experiment.PUBLISHED_MACRO12,
+            "the summary does not reproduce the published macro-12 accuracy")
+    require(round(checks["published_tuebingen"]["value"], 3) == experiment.PUBLISHED_TUEBINGEN,
+            "the summary does not reproduce the published Tuebingen accuracy")
 require(checks["gdeci_invariance"]["passed"],
         "the published energy is not orientation-invariant on tie-free pairs")
 require(checks["normalized_variant_moves"]["passed"],
@@ -257,7 +260,11 @@ for label, _, _ in experiment.margin_columns():
     require(label in summary["tuebingen"]["weighted"]["accuracy"],
             f"missing weighted Tuebingen accuracy for {label}")
 
-print("validated: 1,899 pairs, 13 suites, reproduced published accuracies, "
+reproduced = ("reproduced published accuracies"
+              if experiment.FROZEN_M == experiment.PUBLISHED_AT_M else
+              f"m = {experiment.FROZEN_M} (published accuracies are for "
+              f"m = {experiment.PUBLISHED_AT_M}, not compared)")
+print(f"validated: 1,899 pairs, 13 suites, {reproduced}, "
       "orientation invariance of the published energy on L = D - W, and 7 "
       "non-empty artifacts")
 PY
diff --git a/run_nlogn.txt b/run_nlogn.txt
index 1f49bec..1721674 100644
--- a/run_nlogn.txt
+++ b/run_nlogn.txt
@@ -71,9 +71,10 @@ WHAT IT COMPUTES
       sym    variant :  S = y^T (I - D^-1/2 W D^-1/2) y / M
 
   Decide X -> Y when the forward score is the smaller of the two.  The
-  multiplier is m = 0.07362, the value frozen in the paper; it was selected on a
-  disjoint synthetic generator and is not re-selected here.  Pass --m to change
-  it, but note that any such number is then no longer held out.
+  multiplier m is the rank-transform value frozen in bandwidth.json, written by
+  select_bandwidth.py from 300 synthetic CDT pairs disjoint from every benchmark;
+  it is not re-selected here.  Pass --m to change it, but note that any such
+  number is then no longer held out.
 
 
 --------------------------------------------------------------------------------
diff --git a/run_orientation_flip_test.py b/run_orientation_flip_test.py
index aeccec7..ca6e5c4 100644
--- a/run_orientation_flip_test.py
+++ b/run_orientation_flip_test.py
@@ -2,7 +2,7 @@
 
 GDECI scores a direction by the UNNORMALIZED Laplacian energy
 E = v^T (D - W) v of the effect ranks on the graph of the cause ranks, with
-self-loops in W and the frozen multiplier m = 0.07362, and returns the direction
+self-loops in W and the frozen multiplier m of bandwidth.json, and returns the direction
 with the smaller energy per unit edge mass.  The rank transform is invariant to
 any increasing map of either variable, but negation is decreasing: it reverses
 the rank order, v -> 1 - v.
@@ -74,20 +74,24 @@ sys.path.insert(0, ROOT)
 
 import datasets as D
 from lap_nlogn import kernel_for, rank_grid
+from bandwidth_config import LEGACY_MULTIPLIERS, load_multiplier
 # decision(), wilson() and accuracy_stats() are reused unchanged so that tie
 # handling, interval arithmetic and the "ties count as incorrect" convention are
 # identical to the smoothness experiment.
 from run_smoothness_experiment import accuracy_stats, decision, wilson
 
-FROZEN_M = 0.07362
+FROZEN_M = load_multiplier('rank')
 # Sign applied to the raw cause and effect arrays before any preprocessing.
 CONFIGS = {"orig": (1.0, 1.0), "flipX": (-1.0, 1.0),
            "flipY": (1.0, -1.0), "flipBoth": (-1.0, -1.0)}
 FLIPS = ("flipX", "flipY", "flipBoth")
 SCORES = ("gdeci", "sym")
-# Published GDECI reference values this test must reproduce in `orig`.
+# Published GDECI reference values this test must reproduce in `orig`.  They
+# were computed at PUBLISHED_AT_M, so they are only checked when bandwidth.json
+# holds that multiplier.
 PUBLISHED_MACRO12 = 0.776
 PUBLISHED_TUEBINGEN = 0.677
+PUBLISHED_AT_M = LEGACY_MULTIPLIERS['rank']
 # Tolerance for the orientation invariance of the published energy.  The four
 # configurations evaluate mathematically identical quadratic forms through
 # different FFT operand orders, so agreement is to rounding, not to the bit.
@@ -299,14 +303,22 @@ def run_sanity_checks(df):
     macro12 = float(np.mean([correct_mask(df[df.benchmark == name], "gdeci_orig").mean()
                              for name in D.SYNTHETIC]))
     tuebingen = float(correct_mask(df[df.benchmark == "Tuebingen"], "gdeci_orig").mean())
-    checks["published_macro12"] = {"value": macro12, "expected": PUBLISHED_MACRO12,
-                                   "passed": round(macro12, 3) == PUBLISHED_MACRO12}
-    checks["published_tuebingen"] = {"value": tuebingen, "expected": PUBLISHED_TUEBINGEN,
-                                     "passed": round(tuebingen, 3) == PUBLISHED_TUEBINGEN}
-    if not checks["published_macro12"]["passed"]:
+    if FROZEN_M == PUBLISHED_AT_M:
+        checks["published_macro12"] = {"value": macro12, "expected": PUBLISHED_MACRO12,
+                                       "passed": round(macro12, 3) == PUBLISHED_MACRO12}
+        checks["published_tuebingen"] = {"value": tuebingen, "expected": PUBLISHED_TUEBINGEN,
+                                         "passed": round(tuebingen, 3) == PUBLISHED_TUEBINGEN}
+    else:
+        note = (f"skipped: the published values were computed at m = {PUBLISHED_AT_M}, "
+                f"bandwidth.json selects m = {FROZEN_M}")
+        checks["published_macro12"] = {"value": macro12, "expected": None,
+                                       "passed": None, "note": note}
+        checks["published_tuebingen"] = {"value": tuebingen, "expected": None,
+                                         "passed": None, "note": note}
+    if checks["published_macro12"]["passed"] is False:
         problems.append(f"macro accuracy of the published score is {macro12:.4f}, "
                         f"expected {PUBLISHED_MACRO12:.3f}")
-    if not checks["published_tuebingen"]["passed"]:
+    if checks["published_tuebingen"]["passed"] is False:
         problems.append(f"Tuebingen accuracy of the published score is {tuebingen:.4f}, "
                         f"expected {PUBLISHED_TUEBINGEN:.3f}")
 
@@ -480,6 +492,19 @@ def make_figures(df, summary, output_dir):
     plt.close(fig)
 
 
+def published_line(checks):
+    """The report line for the published-accuracy check."""
+    macro, tue = checks["published_macro12"], checks["published_tuebingen"]
+    if macro["expected"] is None:
+        return (f"- GDECI in `orig`: macro12 {macro['value']:.3f}, Tuebingen "
+                f"{tue['value']:.3f}; comparison with the published values "
+                f"{macro['note']}")
+    return (f"- published GDECI reproduced in `orig`: macro12 {macro['value']:.3f} "
+            f"(expected {macro['expected']:.3f}), Tuebingen {tue['value']:.3f} "
+            f"(expected {tue['expected']:.3f}) -- "
+            f"{'PASS' if macro['passed'] and tue['passed'] else 'FAIL'}")
+
+
 def write_report(summary, path):
     macro = summary["macro12"]
     tue = summary["tuebingen"]
@@ -494,12 +519,7 @@ def write_report(summary, path):
         "",
         "## Sanity checks",
         "",
-        f"- published GDECI reproduced in `orig`: macro12 "
-        f"{checks['published_macro12']['value']:.3f} "
-        f"(expected {checks['published_macro12']['expected']:.3f}), Tuebingen "
-        f"{checks['published_tuebingen']['value']:.3f} "
-        f"(expected {checks['published_tuebingen']['expected']:.3f}) -- "
-        f"{'PASS' if checks['published_macro12']['passed'] and checks['published_tuebingen']['passed'] else 'FAIL'}",
+        published_line(checks),
         f"- GDECI invariant over the four orientations on the "
         f"{checks['gdeci_invariance']['tie_free_pairs']} tie-free pairs: worst "
         f"relative margin deviation "
diff --git a/run_smoothness_experiment.py b/run_smoothness_experiment.py
index e993207..095ef19 100644
--- a/run_smoothness_experiment.py
+++ b/run_smoothness_experiment.py
@@ -20,7 +20,8 @@ Protocol, matching Table 1(b):
   * decisions are strict: X -> Y iff the forward value is smaller, so an exact
     tie counts as incorrect.  No numerical tolerance is applied;
   * the full score at s = 1 must reproduce the Table 1(b) GDECI decisions pair by
-    pair; this is asserted.
+    pair; this is asserted whenever per_pair.csv was computed with the same
+    multiplier (bandwidth.json).
 
 In addition, the accuracy of the full score at every bandwidth s in
 {0.2, ..., 1.0} is reported exactly as in `ablation_v2/ablation_v2.py` (same
@@ -58,9 +59,10 @@ sys.path.insert(0, ROOT)
 
 import datasets as D
 from lap_nlogn import FastGridKernel, grid_sigma, kernel_for, rank_grid
+from bandwidth_config import LEGACY_MULTIPLIERS, load_multiplier
 
 
-FROZEN_M = 0.07362
+FROZEN_M = load_multiplier('rank')
 FRACTIONS = np.round(np.arange(1, 11) / 10.0, 1)       # 0.1, 0.2, ..., 1.0
 FIT_FRACTIONS = FRACTIONS[:5]                            # 0.1, ..., 0.5
 CURVE_FRACTIONS = FRACTIONS[1:]                          # 0.2, ..., 1.0 (as ablation_v2)
@@ -478,7 +480,13 @@ def run_crosschecks(means, seeds):
     table_path = os.path.join(BENCH_DIR, "results", "per_pair.csv")
     if os.path.exists(table_path):
         table = pd.read_csv(table_path)
-        if "unif_correct" in table:
+        # Files written before bandwidth.json carry no multiplier column.
+        table_m = (table.m_rank.unique().tolist() if "m_rank" in table
+                   else [LEGACY_MULTIPLIERS["rank"]])
+        if table_m != [FROZEN_M]:
+            out["table_1b"] = {"skipped": f"per_pair.csv was computed at m = {table_m}, "
+                                          f"not m = {FROZEN_M}; rerun run_benchmark.py"}
+        elif "unif_correct" in table:
             m = means.merge(table[["benchmark", "pair_id", "unif_correct"]],
                             on=["benchmark", "pair_id"], validate="one_to_one")
             mism = int((np.abs(m.full_correct - m.unif_correct) > 1e-12).sum())
@@ -486,7 +494,11 @@ def run_crosschecks(means, seeds):
             if len(m) == len(means) and mism:
                 raise SystemExit(f"full score differs from Table 1(b) on {mism} pairs")
     ab_path = os.path.join(ROOT, "ablation_v2", "results", "per_pair_seeds.csv")
-    if os.path.exists(ab_path):
+    # ablation_v2 records no multiplier; it was run at the legacy one.
+    if os.path.exists(ab_path) and FROZEN_M != LEGACY_MULTIPLIERS["rank"]:
+        out["ablation_v2_curve"] = {"skipped": f"ablation_v2 was computed at m = "
+                                               f"{LEGACY_MULTIPLIERS['rank']}, not m = {FROZEN_M}"}
+    elif os.path.exists(ab_path):
         ab = pd.read_csv(ab_path).rename(columns={"suite": "benchmark"})
         m = seeds.merge(ab, on=["benchmark", "pair_id", "seed"], validate="one_to_one")
         mism = 0
@@ -637,11 +649,15 @@ def write_report(summary, curve, path):
         for label, col in (("pooled 1899", "pooled"), ("macro-12", "macro12"),
                            ("Tuebingen", "tuebingen")))
     checks = []
-    if "table_1b" in cc:
+    for key, what in (("table_1b", "full score vs Table 1(b)"),
+                      ("ablation_v2_curve", "accuracy-vs-sigma decisions vs `ablation_v2`")):
+        if "skipped" in cc.get(key, {}):
+            checks.append(f"{what}: skipped, {cc[key]['skipped']}")
+    if "table_1b" in cc and "skipped" not in cc["table_1b"]:
         checks.append(f"full score vs Table 1(b) (`per_pair.csv:unif_correct`): "
                       f"{cc['table_1b']['mismatches']} mismatches over "
                       f"{cc['table_1b']['matched_pairs']} pairs")
-    if "ablation_v2_curve" in cc:
+    if "ablation_v2_curve" in cc and "skipped" not in cc["ablation_v2_curve"]:
         checks.append(f"accuracy-vs-sigma decisions vs `ablation_v2`: "
                       f"{cc['ablation_v2_curve']['mismatches']} mismatches over "
                       f"{cc['ablation_v2_curve']['matched_pair_seeds']} pair-seeds x "
````
