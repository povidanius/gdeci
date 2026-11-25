"""Compare a select_bandwidth.py rerun with the repository's frozen bandwidth file.

    python compare_to_reference.py --new /tmp/rerun.json --new-pairs selection_pairs.npz

The baseline is ../bandwidth.json, the one bandwidth file the repository keeps and
every script reads; the pairs and the environment of the run that produced it are
in reference/.

Reports, in order of where a difference can enter:
  1. software versions of the two runs, from the records in the two
     bandwidth.json files and from the two environment reports, which cover
     the libraries bandwidth.json does not record (scikit-learn above all);
  2. the generated pairs, per pair and per CDT mechanism: bit-identical,
     numerically close (max |diff| <= 1e-10), or different;
  3. the accuracy curves over the multiplier grid and the selected multipliers.

If the pairs differ, the difference comes from generation (library versions,
BLAS/LAPACK, CPU), not from the GDECI score; score_reference_pairs.py then
checks the scoring on its own, on the saved pairs.
"""
import argparse
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REF = os.path.join(HERE, 'reference')

from bandwidth_config import bandwidth_path, load_bandwidth


# The libraries CDT draws through when it generates a pair.  bandwidth.json
# records only a subset of them, so they are compared from the environment
# reports as well; environment_report.py prints them as padded "name value".
GENERATION_LIBRARIES = ('python', 'numpy', 'scipy', 'sklearn', 'torch', 'cdt',
                        'pandas', 'joblib', 'networkx')


def read_environment(path):
    """The 'name value' header of an environment_report.py file, as a dict."""
    out = {}
    with open(path) as fh:
        for line in fh:
            if not line.strip():                  # the header ends at a blank line
                break
            if line.startswith('numpy BLAS/LAPACK:'):
                out['BLAS'] = line.split(':', 1)[1].strip()
                continue
            field = re.split(r'\s{2,}', line.rstrip('\n'), maxsplit=1)
            if len(field) == 2:
                out[field[0].strip()] = field[1].strip()
    return out


def compare_software(new, ref, env_new, env_ref):
    """Section 1: versions from the two bandwidth.json records, then from the
    two environment reports.  Returns True if a library known to steer
    generation differs."""
    differs = set()
    print('  recorded in bandwidth.json:')
    for k in sorted(set(new['software']) | set(ref['software'])):
        a, b = new['software'].get(k), ref['software'].get(k)
        if a != b:
            differs.add(k)
        print(f'    {k:8s} new {str(a):16s} frozen {str(b):16s} '
              f'{"" if a == b else "<-- differs"}')
    if env_new is None or env_ref is None:
        print('  (pass --env-new and --env-ref, or run environment_report.py, to '
              'compare scikit-learn\n   and the other libraries bandwidth.json '
              'does not record)')
        return bool(differs & set(GENERATION_LIBRARIES))
    extra = [k for k in GENERATION_LIBRARIES
             if k not in new['software'] and (k in env_new or k in env_ref)]
    if extra:
        print('  from the environment reports (not recorded in bandwidth.json):')
        for k in extra:
            a, b = env_new.get(k), env_ref.get(k)
            if a != b:
                differs.add(k)
            print(f'    {k:8s} new {str(a):16s} frozen {str(b):16s} '
                  f'{"" if a == b else "<-- differs"}')
    if 'sklearn' in differs:
        print('  scikit-learn differs, which by itself changes every generated pair:')
        print('    CDT\'s default cause generator (cdt.data.causal_mechanisms.gmm_cause)')
        print('    calls GaussianMixture.fit, which draws from numpy\'s global')
        print('    RandomState; how many draws that takes depends on the version, so')
        print('    every later draw of the pair comes from a different stream position.')
    return bool(differs & set(GENERATION_LIBRARIES))


def compare_pairs(new_path, ref_path):
    new, ref = np.load(new_path), np.load(ref_path)
    if new['cause'].shape != ref['cause'].shape:
        print(f'  pair arrays have different shapes: {new["cause"].shape} vs '
              f'{ref["cause"].shape} (different --n-pairs / --npoints?)')
        return
    mech = ref['mechanism']
    if not np.array_equal(new['mechanism'], mech):
        print('  mechanism assignment differs')
    status = []
    for i in range(len(mech)):
        a = np.stack([new['cause'][i], new['effect'][i]])
        b = np.stack([ref['cause'][i], ref['effect'][i]])
        if np.array_equal(a, b):
            status.append('identical')
        elif np.max(np.abs(a - b)) <= 1e-10:
            status.append('close')
        else:
            status.append('different')
    status = np.array(status)
    print(f'  {"mechanism":12s} {"identical":>9s} {"close":>6s} {"different":>9s}')
    for m in dict.fromkeys(mech.tolist()):
        s = status[mech == m]
        print(f'  {m:12s} {np.sum(s == "identical"):9d} {np.sum(s == "close"):6d} '
              f'{np.sum(s == "different"):9d}')
    first = np.where(status == 'different')[0]
    if len(first):
        print(f'  first different pair: index {first[0]} ({mech[first[0]]})')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--new', required=True,
                    help='bandwidth record of the rerun to check '
                         '(select_bandwidth.py --out)')
    ap.add_argument('--frozen', default=None,
                    help='baseline to compare against '
                         '(default: the single frozen file, %s)' % bandwidth_path())
    ap.add_argument('--new-pairs', default=None,
                    help='pairs saved by select_bandwidth.py --save-pairs')
    ap.add_argument('--ref-dir', default=REF)
    ap.add_argument('--env-new', default=os.path.join(HERE, 'environment_new.txt'),
                    help='environment_report.py output of this machine')
    ap.add_argument('--env-ref', default=None,
                    help='environment report of the reference run '
                         '(default: <ref-dir>/environment.txt)')
    args = ap.parse_args()

    new = load_bandwidth(args.new)
    ref = load_bandwidth(args.frozen)

    env_ref_path = args.env_ref or os.path.join(args.ref_dir, 'environment.txt')
    envs = []
    for path in (args.env_new, env_ref_path):
        try:
            envs.append(read_environment(path))
        except OSError:
            print(f'  (no environment report at {path})')
            envs.append(None)

    print('1. software')
    compare_software(new, ref, *envs)

    print('\n2. generated pairs')
    for k in ('n_pairs', 'npoints', 'seed'):
        if new['data'][k] != ref['data'][k]:
            print(f'  data.{k}: new {new["data"][k]} vs reference {ref["data"][k]} <-- differs')
    if args.new_pairs:
        compare_pairs(args.new_pairs, os.path.join(args.ref_dir, 'selection_pairs.npz'))
    else:
        print('  (pass --new-pairs to compare the pairs themselves)')

    print('\n3. accuracy curves and selection')
    if new['grid']['m'] != ref['grid']['m']:
        print('  the multiplier grids differ; curves are not comparable point by point')
    else:
        for kind in ('rank', 'std'):
            a = np.array(new['grid'][f'accuracy_{kind}'])
            b = np.array(ref['grid'][f'accuracy_{kind}'])
            print(f'  {kind}: max |accuracy difference| over the grid {np.max(np.abs(a - b)):.4f}'
                  f' ({int(np.sum(a != b))} of {len(a)} grid points differ)')
    for kind in ('rank', 'std'):
        sn, sr = new['selection'][kind], ref['selection'][kind]
        print(f'  {kind}: new m = {new["multipliers"][kind]:<8g} (acc {sn["accuracy"]:.3f}, '
              f'within 2pp {sn["within_2pp"]})   frozen m = {ref["multipliers"][kind]:<8g} '
              f'(acc {sr["accuracy"]:.3f}, within 2pp {sr["within_2pp"]})')
    same = new['multipliers'] == ref['multipliers'] and new['grid'] == ref['grid']
    print('\nresult:', 'IDENTICAL to the frozen bandwidth.json' if same
          else 'differs from the frozen bandwidth.json')


if __name__ == '__main__':
    main()
