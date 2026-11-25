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
