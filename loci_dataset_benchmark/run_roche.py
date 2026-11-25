"""ROCHE (Tran et al., SDM 2024) on every benchmark pair, at the authors' settings.

Source: https://github.com/quangdzuytran/ROCHE (commit bed79bd), cloned to
../roche-src and used unchanged.  The call is exactly the one in the authors'
run.py:

    roche(x, y, independence_test=True, return_function=False, n_steps=5000)

i.e. a neural heteroscedastic Student-t fit in both directions (5000 full-batch
Adam epochs, seed 711, deterministic) followed by the HSIC residual-independence
score; positive means x -> y.  Cause and effect are standardized separately
first, as run.py does (`preprocessor=StandardScaler()`).  The cause is always
passed first, so a positive score is a correct decision.

Memory.  The authors' HSIC builds about eight dense n-by-n float64 matrices
(Gram, centring, ones, identity, products).  For pairs with n > LEAN_N (only
Tuebingen pair 0069, n = 16382, ~2 GB per matrix) that does not fit next to the
rest of the machine, so for those pairs HSIC is replaced by an algebraically
identical form -- the same Gaussian Gram matrices with the same median-heuristic
bandwidth, trace(K H L H) / n^2 computed as sum(HKH * L) / n^2 -- which needs
three matrices.  Such rows are flagged `lean_hsic=1`.

Results are appended per pair, so the run is resumable.

    python run_roche.py                 # all 1899 pairs -> results/roche.csv
    python run_roche.py --summary       # accuracy table from results/roche.csv
    python run_roche.py --check-published   # rerun vs the authors' released scores
"""
import os

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROCHE_DIR = os.path.join(os.path.dirname(HERE), 'roche-src')
sys.path.insert(0, HERE)

OUT = os.path.join(HERE, 'results', 'roche.csv')
COLUMNS = ['benchmark', 'pair_id', 'n', 'weight', 'roche', 'lean_hsic',
           'seconds', 'error']
LEAN_N = 12000
# our benchmark name -> the authors' result-file suffix
PUBLISHED = {'AN': 'AN', 'AN-s': 'ANs', 'LS': 'LS', 'LS-s': 'LSs', 'MN-U': 'MNU',
             'SIM': 'SIM', 'SIM-c': 'SIMc', 'SIM-G': 'SIMG', 'SIM-ln': 'SIMln',
             'Cha': 'Cha', 'Multi': 'Multi', 'Net': 'Net', 'Tuebingen': 'Tuebingen'}


def _work(task):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, ROCHE_DIR)
    from sklearn.preprocessing import StandardScaler
    import causa.roche as R
    name, pid, cause, effect, weight = task
    prep = lambda v: StandardScaler().fit_transform(
        np.asarray(v, float).reshape(-1, 1)).ravel()
    lean = len(cause) > LEAN_N
    if lean:
        R.HSIC = _lean_hsic_exact
    t0 = time.time()
    try:
        score = float(R.roche(prep(cause), prep(effect), independence_test=True,
                              return_function=False, n_steps=5000, verbose=False))
        err = ''
    except Exception as exc:
        score, err = float('nan'), f'{type(exc).__name__}: {exc}'[:200]
    return dict(benchmark=name, pair_id=pid, n=len(cause), weight=weight,
                roche=score, lean_hsic=int(lean),
                seconds=round(time.time() - t0, 1), error=err)


def _lean_hsic_exact(x, y):
    """Exact HSIC = sum((HKH) * L) / n^2, three n-by-n matrices at most."""
    import torch

    def gram(v):
        v = v.reshape(-1, 1)
        d = (v - v.T) ** 2
        sigma = torch.sqrt(torch.median(d[d != 0]) * 0.5)
        if sigma == 0:
            sigma = sigma + (7. / 3 - 4. / 3 - 1)
        return d.mul_(-0.5 / sigma / sigma).exp_()

    n = x.shape[0]
    K = gram(x)
    r, g = K.mean(0), K.mean()               # K symmetric: row means = col means
    K.sub_(r[None, :]).sub_(r[:, None]).add_(g)      # K <- HKH in place
    L = gram(y)
    return ((K * L).sum() / n / n).cpu().numpy()


def run(workers):
    import datasets as D
    from multiprocessing import Pool

    done = set()
    if os.path.exists(OUT):
        prev = pd.read_csv(OUT)
        done = set(zip(prev.benchmark, prev.pair_id))
        print(f'resuming: {len(done)} pairs already scored')
    else:
        pd.DataFrame(columns=COLUMNS).to_csv(OUT, index=False)

    tasks = [(name, pid, c, e, w) for name, _, _, _ in D.BENCHMARKS
             for pid, c, e, w in D.load(name) if (name, pid) not in done]
    tasks.sort(key=lambda t: len(t[2]))
    groups = [([t for t in tasks if len(t[2]) <= 6000], workers),
              ([t for t in tasks if 6000 < len(t[2]) <= LEAN_N], 2),
              ([t for t in tasks if len(t[2]) > LEAN_N], 1)]
    total, k, t0 = len(tasks), 0, time.time()
    print(f'{total} pairs to score', flush=True)
    for group, nw in groups:
        if not group:
            continue
        print(f'--- {len(group)} pairs, n in [{len(group[0][2])}, '
              f'{len(group[-1][2])}], {nw} workers ---', flush=True)
        with Pool(nw) as pool:
            for row in pool.imap_unordered(_work, group):
                k += 1
                pd.DataFrame([row])[COLUMNS].to_csv(OUT, mode='a', header=False,
                                                    index=False)
                if row['error'] or k % 25 == 0:
                    el = time.time() - t0
                    print(f'[{k}/{total}] {row["benchmark"]}/{row["pair_id"]} '
                          f'n={row["n"]} score={row["roche"]:+.5f} '
                          f'{row["seconds"]}s  elapsed {el / 60:.0f}m '
                          f'eta {el / k * (total - k) / 60:.0f}m {row["error"]}',
                          flush=True)
    print('done in', round((time.time() - t0) / 60, 1), 'min')


def published(name):
    f = os.path.join(ROCHE_DIR, 'results', f'ROCHE_{PUBLISHED[name]}.csv')
    return pd.read_csv(f).set_index('pair_id').score


def summary():
    import datasets as D
    from make_table import wilson
    df = pd.read_csv(OUT)
    gd = pd.read_csv(os.path.join(HERE, 'results', 'per_pair.csv'))
    df = df.merge(gd[['benchmark', 'pair_id', 'unif_correct']],
                  on=['benchmark', 'pair_id'], how='left')
    df['ok'] = np.where(df.roche.isna(), np.nan, (df.roche > 0).astype(float))
    rows = []
    for b in [x[0] for x in D.BENCHMARKS]:
        s = df[df.benchmark == b]
        pub = published(b)
        a = s.ok.mean()
        lo, hi = wilson(a, int(s.ok.notna().sum()))
        agree = ((s.set_index('pair_id').roche > 0) ==
                 (pub.reindex(s.pair_id) > 0).values).mean()
        rows.append(dict(benchmark=b, pairs=len(s), failed=int(s.ok.isna().sum()),
                         roche=a, lo=lo, hi=hi, published=(pub > 0).mean(),
                         agree_published=agree, gdeci=s.unif_correct.mean()))
        if b == 'Tuebingen':
            w = s.weight.values
            keep = s.ok.notna().values
            aw = np.average(s.ok.values[keep], weights=w[keep])
            neff = w[keep].sum() ** 2 / (w[keep] ** 2).sum()
            lo, hi = wilson(aw, neff)
            rows.append(dict(benchmark='Tuebingen (weighted)', pairs=len(s),
                             roche=aw, lo=lo, hi=hi,
                             gdeci=np.average(s.unif_correct, weights=w)))
    t = pd.DataFrame(rows)
    syn = t[t.benchmark.isin(D.SYNTHETIC)]
    t = pd.concat([t, pd.DataFrame([dict(
        benchmark='Synthetic macro (12)', pairs=int(syn.pairs.sum()),
        roche=syn.roche.mean(), published=syn.published.mean(),
        gdeci=syn.gdeci.mean())])])
    pd.set_option('display.width', 160)
    print(t.to_string(index=False, float_format=lambda x: f'{x:.3f}', na_rep=''))
    print(f'\nlean HSIC used on {int(df.lean_hsic.sum())} pair(s); '
          f'median {df.seconds.median():.0f} s per pair, '
          f'{df.seconds.sum() / 3600:.1f} core-hours in total')


def check_published(k=4):
    """Rerun the first k pairs of AN and Cha and print them beside the
    authors' released scores."""
    import datasets as D
    for b in ('AN', 'Cha'):
        pub = published(b)
        for pid, c, e, w in list(D.load(b))[:k]:
            r = _work((b, pid, c, e, w))
            print(f'{b}/{pid}: rerun {r["roche"]:+.6f}  published {pub[pid]:+.6f}  '
                  f'({r["seconds"]} s)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--check-published', action='store_true')
    a = ap.parse_args()
    if a.summary:
        summary()
    elif a.check_published:
        check_published()
    else:
        run(a.workers)
