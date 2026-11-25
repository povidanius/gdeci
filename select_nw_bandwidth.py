"""Select the bandwidth of copula Nadaraya-Watson RECI and freeze it in nw_bandwidth.json.

NW-RECI on the copula scale maps both variables to the rank grid
u_k = rank_k / (n + 1), exactly as GDECI does, regresses each on the other by
Nadaraya-Watson with the Gaussian kernel

    sigma = m * median_{i<j} |u_i - u_j|,    W_ij = exp(-(u_i - u_j)^2 / (2 sigma^2)),

and chooses the direction with the smaller leave-one-out mean squared error.

The multiplier m is selected exactly as select_bandwidth.py selects GDECI's:
the same 300 Causal Discovery Toolbox pairs (same generator, seeds, mechanisms
and redraw rule, imported from that script), the same log-spaced grid, the same
criterion -- orientation accuracy, ties in the score counting as errors, pairs
with ties averaged over the tie seeds 0-9 -- and the same rule for a run of
maximizers.  Nothing here reads loci/data/ or pairs/.  GDECI and NW-RECI are
therefore tuned on identical data with an identical procedure, and differ only
in the score.

Leave-one-out fit.  On the rank grid the kernel matrix is Toeplitz, so the fit
is the FFT convolution of lap_nlogn.FastGridKernel, O(n log n):

    fitted_i = (sum_j W_ij y_j - W_ii y_i) / (d_i - W_ii).

A multiplier whose leave-one-out weight sums fall below NW_MIN_WEIGHT anywhere
gives no fit there; it scores as an error.

    python select_nw_bandwidth.py                  # writes nw_bandwidth.json
    python select_nw_bandwidth.py --save-pairs selection_pairs.npz

Runtime: about two minutes on eight cores.
"""
import os

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import datetime
import json
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import select_bandwidth as sb
from bandwidth_config import DEFAULT_PATH as GDECI_PATH
from lap_nlogn import kernel_for, rank_grid

DEFAULT_PATH = os.path.join(HERE, 'nw_bandwidth.json')
NW_MIN_WEIGHT = 1e-6        # well above the FFT round-off of the kernel sums


def nw_loo_mse(u, v, m):
    """Leave-one-out Nadaraya-Watson MSE of v on u and of u on v, at multiplier m.

    u and v are rank-grid vectors.  Returns (inf, inf) when some leave-one-out
    weight sum is below NW_MIN_WEIGHT.
    """
    K = kernel_for(len(u), m)
    den = K.deg - K.g0
    if den.min() < NW_MIN_WEIGHT:
        return np.inf, np.inf
    Y = np.vstack([v[np.argsort(u)], u[np.argsort(v)]])
    fit = (K.matvec(Y) - K.g0 * Y) / den
    f, r = np.mean((Y - fit) ** 2, axis=1)
    return float(f), float(r)


def nw_accuracy(cause, effect, ms):
    """Per-multiplier fraction of tie seeds on which NW-RECI picks cause -> effect.

    Ranks are drawn as lap_nlogn.score draws them: cause first, then effect, from
    one generator per seed.
    """
    seeds = (sb.TIE_SEEDS if (sb._has_ties(cause) or sb._has_ties(effect))
             else sb.TIE_SEEDS[:1])
    acc = np.zeros(len(ms))
    for s in seeds:
        rng = np.random.default_rng(s)
        u, v = rank_grid(cause, rng), rank_grid(effect, rng)
        for k, m in enumerate(ms):
            f, r = nw_loo_mse(u, v, m)
            acc[k] += f < r
    return acc / len(seeds)


def score_pair(task):
    index, cause, effect, ms = task
    return index, nw_accuracy(cause, effect, ms)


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

    grid = sb.make_grid(args.grid_min, args.grid_max, args.grid_points)
    mechs = [sb.MECHANISMS[i % len(sb.MECHANISMS)] for i in range(args.n_pairs)]
    print(f'generating {args.n_pairs} CDT pairs (n={args.npoints}, seed={args.seed}, '
          f'jobs={args.jobs})', flush=True)
    pairs = sb.run_pool(sb.generate_pair,
                        [(i, mechs[i], args.npoints, args.seed) for i in range(args.n_pairs)],
                        args.jobs, 'generated')
    if args.save_pairs:
        np.savez_compressed(args.save_pairs,
                            cause=np.stack([p[2] for p in pairs]),
                            effect=np.stack([p[3] for p in pairs]),
                            mechanism=np.array([p[1] for p in pairs]))
        print('wrote', args.save_pairs)

    print(f'scoring at {len(grid)} multipliers in [{grid[0]}, {grid[-1]}]', flush=True)
    scored = sb.run_pool(score_pair, [(p[0], p[2], p[3], grid) for p in pairs],
                         args.jobs, 'scored')
    per_pair = np.stack([s[1] for s in scored])                # pairs x multipliers
    curve = per_pair.mean(axis=0)
    i, (s, e) = sb.select(grid, curve)
    mech_arr = np.array([p[1] for p in pairs])
    detail = {
        'accuracy': float(curve[i]),
        'maximizing_run': [float(grid[s]), float(grid[e])],
        'within_1pp': sb.near_optimal_range(grid, curve, 0.01),
        'within_2pp': sb.near_optimal_range(grid, curve, 0.02),
        'accuracy_by_mechanism': {
            mk: float(per_pair[mech_arr == mk, i].mean()) for mk in sb.MECHANISMS},
    }

    # GDECI on the same pairs, when bandwidth.json was selected on the same draw.
    gdeci = None
    if os.path.exists(GDECI_PATH):
        g = json.load(open(GDECI_PATH))
        same = (g['grid']['m'] == grid.tolist()
                and all(g['data'][k] == v for k, v in
                        (('n_pairs', args.n_pairs), ('npoints', args.npoints),
                         ('seed', args.seed))))
        if same:
            gc = np.array(g['grid']['accuracy_rank'])
            gdeci = {'multiplier': g['multipliers']['rank'],
                     'accuracy': g['selection']['rank']['accuracy'],
                     'nw_accuracy_at_gdeci_multiplier': float(
                         curve[int(np.argmin(np.abs(grid - g['multipliers']['rank'])))]),
                     'gdeci_accuracy_at_nw_multiplier': float(gc[i])}

    record = {
        'multipliers': {'rank': float(grid[i])},
        'description': (
            'Frozen bandwidth multiplier m of copula Nadaraya-Watson RECI, '
            'sigma = m * median_{i<j}|u_i - u_j| on the rank grid T_unif, decision '
            'by the smaller leave-one-out MSE.  Selected exactly as GDECI\'s '
            '(select_bandwidth.py), on the same synthetic CDT pairs; written by '
            'select_nw_bandwidth.py.'),
        'selection': {
            'criterion': 'orientation accuracy (strict: ties in the score count as '
                         'errors), averaged over tie seeds for pairs with ties',
            'tie_rule': 'middle grid point of the longest run of grid maximizers',
            'rank': detail,
            'gdeci_on_same_pairs': gdeci,
        },
        'data': {
            'generator': 'select_bandwidth.generate_pair (cdt.data.CausalPairGenerator, '
                         'defaults)',
            'mechanisms': {mk: int((mech_arr == mk).sum()) for mk in sb.MECHANISMS},
            'n_pairs': args.n_pairs,
            'npoints': args.npoints,
            'seed': args.seed,
            'redrawn_pairs': int(sum(p[4] > 0 for p in pairs)),
            'pairs_with_ties': int(sum(sb._has_ties(p[2]) or sb._has_ties(p[3])
                                       for p in pairs)),
            'tie_seeds': list(sb.TIE_SEEDS),
        },
        'grid': {'m': grid.tolist(), 'accuracy_rank': curve.round(6).tolist()},
        'created': datetime.date.today().isoformat(),
        'software': sb.versions(),
    }
    with open(args.out, 'w') as fh:
        json.dump(record, fh, indent=1)
        fh.write('\n')

    print(f'\nNW-RECI  m = {grid[i]:<8g} accuracy {detail["accuracy"]:.3f}  '
          f'maximizers {detail["maximizing_run"]}  within 1pp {detail["within_1pp"]}  '
          f'within 2pp {detail["within_2pp"]}')
    if gdeci:
        print(f'GDECI    m = {gdeci["multiplier"]:<8g} accuracy {gdeci["accuracy"]:.3f} '
              f'on the same pairs; NW-RECI at GDECI\'s m '
              f'{gdeci["nw_accuracy_at_gdeci_multiplier"]:.3f}, GDECI at NW-RECI\'s m '
              f'{gdeci["gdeci_accuracy_at_nw_multiplier"]:.3f}')
    print('wrote', args.out)


if __name__ == '__main__':
    main()
