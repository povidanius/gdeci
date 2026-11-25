"""How much does the selected rank multiplier depend on the random 300-pair draw?

    python seed_variability.py --seeds 0,1,2,3,4,5,6,7,8,9 --out seed_variability_rank.npz

For every generation seed, draws 300 CDT pairs exactly as select_bandwidth.py
does, scores the rank (T_unif) GDECI over the same multiplier grid, and selects
m with the same rule.  Also pools all seeds into one curve, and bootstraps the
selection over the pairs of the first seed.  Rank score only: it is the main
method and takes about two minutes per seed on eight cores.
"""
import os

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import select_bandwidth as sb

GRID = sb.make_grid(0.005, 2.0, 201)          # the select_bandwidth.py defaults


def rank_task(t):
    i, cause, effect = t
    return i, sb.rank_accuracy(cause, effect, GRID)


def nearest(m):
    return int(np.argmin(np.abs(np.log(GRID) - np.log(m))))


def describe(curve):
    i, _ = sb.select(GRID, curve)
    return (f'selected m = {GRID[i]:<7g} acc {curve[i]:.3f} | acc at m~0.1821 '
            f'{curve[nearest(0.1821)]:.3f}, m~0.33 {curve[nearest(0.33)]:.3f}, '
            f'm~0.07362 {curve[nearest(0.07362)]:.3f} | within 2pp '
            f'{sb.near_optimal_range(GRID, curve, 0.02)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--seeds', default='0,1,2,3,4,5,6,7,8,9')
    ap.add_argument('--n-pairs', type=int, default=300)
    ap.add_argument('--npoints', type=int, default=1000)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--out', default='seed_variability_rank.npz')
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(',')]
    results = {}
    for seed in seeds:
        tasks = [(i, sb.MECHANISMS[i % len(sb.MECHANISMS)], args.npoints, seed)
                 for i in range(args.n_pairs)]
        pairs = sb.run_pool(sb.generate_pair, tasks, args.jobs, f'seed {seed} generated')
        scored = sb.run_pool(rank_task, [(p[0], p[2], p[3]) for p in pairs],
                             args.jobs, f'seed {seed} scored')
        results[seed] = np.stack([s[1] for s in scored])          # pairs x grid
        print(f'seed {seed}: {describe(results[seed].mean(axis=0))}', flush=True)

    np.savez_compressed(args.out, grid=GRID, **{f'seed{s}': a for s, a in results.items()})
    print('wrote', args.out)

    pooled = np.concatenate(list(results.values()))
    print(f'\npooled {len(pooled)} pairs: {describe(pooled.mean(axis=0))}')
    picks = [GRID[sb.select(GRID, results[s].mean(axis=0))[0]] for s in seeds]
    print(f'selected m over seeds: min {min(picks):g}, median {np.median(picks):g}, '
          f'max {max(picks):g}')

    # Bootstrap over the pairs of one draw.  This understates the seed-to-seed
    # spread, since every resample reuses the same pairs.
    acc = results[seeds[0]]
    rng = np.random.default_rng(0)
    boot = np.array([GRID[sb.select(GRID, acc[rng.integers(0, len(acc), len(acc))]
                                    .mean(axis=0))[0]] for _ in range(2000)])
    print(f'bootstrap over seed-{seeds[0]} pairs (2000 resamples): selected m quantiles '
          f'5/25/50/75/95% = {np.round(np.quantile(boot, [.05, .25, .5, .75, .95]), 4).tolist()}')


if __name__ == '__main__':
    main()
