"""Score the frozen pairs with this machine's code and compare the curves.

    python score_reference_pairs.py            # rank score only, ~1 min
    python score_reference_pairs.py --std      # also the dense standardized score, ~15 min

This takes generation out of the comparison: it uses pairs that were saved once
(reference/selection_pairs.npz) and only recomputes the GDECI scores over the
grid of the repository's single bandwidth file, ../bandwidth.json, whose stored
accuracy curves it compares them with.  If the curves match here but a full
select_bandwidth.py run does not, the difference is in pair generation.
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
from bandwidth_config import bandwidth_path, load_bandwidth


def task(t):
    i, cause, effect, grid, with_std = t
    import torch
    torch.set_num_threads(1)
    rank = sb.rank_accuracy(cause, effect, grid)
    std = sb.std_accuracy(cause, effect, grid) if with_std else None
    return i, rank, std


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--std', action='store_true', help='also the standardized score')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--ref-dir', default=os.path.join(HERE, 'reference'),
                    help='folder holding the saved pairs')
    ap.add_argument('--frozen', default=None,
                    help='the bandwidth file to score against '
                         '(default: the single frozen one, %s)' % bandwidth_path())
    args = ap.parse_args()

    ref = load_bandwidth(args.frozen)
    print('scoring against', args.frozen or bandwidth_path())
    pairs = dict(np.load(os.path.join(args.ref_dir, 'selection_pairs.npz')).items())
    grid = np.array(ref['grid']['m'])
    tasks = [(i, pairs['cause'][i], pairs['effect'][i], grid, args.std)
             for i in range(len(pairs['cause']))]
    out = sb.run_pool(task, tasks, args.jobs, 'scored')

    kinds = ('rank', 'std') if args.std else ('rank',)
    for k, kind in enumerate(kinds, 1):
        per_pair = np.stack([r[k] for r in out])
        curve = per_pair.mean(axis=0)
        frozen = np.array(ref['grid'][f'accuracy_{kind}'])
        diff = np.abs(curve.round(6) - frozen)
        i, _ = sb.select(grid, curve)
        print(f'{kind}: m = {grid[i]:g} (frozen {ref["multipliers"][kind]:g}), '
              f'max |curve - frozen| = {diff.max():.2e} over {len(grid)} grid points '
              f'-> {"MATCH" if diff.max() < 1e-6 else "DIFFERS"}')


if __name__ == '__main__':
    main()
