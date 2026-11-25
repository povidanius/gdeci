#!/usr/bin/env bash
# Rerun the bandwidth selection and compare it with the frozen ../bandwidth.json.
#
#   ./run.sh                      full selection (~15 min on 8 cores), then compare
#   ./run.sh --score-only         only rescore the saved pairs (rank, ~1 min)
#   ./run.sh --score-only --std   ... and the dense standardized score (~15 min)
#
# JOBS (default: cores - 1) and PYTHON (default: python) can be set in the
# environment.
#
# The repository keeps one bandwidth file, ../bandwidth.json, and this script does
# not write it: the rerun goes to a temporary file and is compared against it, so a
# replication never silently changes what the benchmarks score with.  Regenerating
# the frozen file is a deliberate `python select_bandwidth.py` (it writes exactly
# that file), or a copy of the temporary record this script names at the end.
# Outputs in this folder: selection_pairs.npz and environment_new.txt.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PYTHON:-python}"
JOBS="${JOBS:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}"

# One BLAS/OpenMP thread per process, which is what the reference run computed
# with.  The Python scripts ask for the same with os.environ.setdefault before
# they import numpy, but setdefault yields to a value already exported by the
# caller, and the thread count is not neutral for generation: with several
# threads CDT's Gaussian-process mechanisms (gp_add and gp_mix, 86 of the 300
# pairs) sample through a multithreaded SVD and come out different, while the
# other five mechanisms are unaffected.  Exporting here makes the run
# independent of the caller's shell.  reference/environment.txt shows these as
# "(unset)" because the reference shell did not export them and the scripts'
# own defaults applied -- the same single-threaded run, so environment_new.txt
# now showing "1" is the one expected difference from that file.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

"$PY" environment_report.py > environment_new.txt
echo "wrote environment_new.txt (compare with reference/environment.txt)"

# Say up front whether this environment can reproduce the reference pairs at
# all.  Generation draws from numpy's global RandomState through CDT, and how
# many draws are consumed there depends on the library versions -- in
# particular on scikit-learn, whose GaussianMixture.fit is called by CDT's
# default cause generator (cdt.data.causal_mechanisms.gmm_cause).
"$PY" - <<'PYEOF' || true
import importlib
import io
from contextlib import redirect_stdout

MODULE = {'scikit-learn': 'sklearn'}
pins = {}
for line in open('requirements.txt'):
    line = line.split('#')[0].strip()
    if '==' in line:
        name, version = line.split('==')
        pins[name.strip()] = version.strip()

bad = []
for name, want in sorted(pins.items()):
    with redirect_stdout(io.StringIO()):          # cdt prints a CUDA banner on import
        try:
            have = importlib.import_module(MODULE.get(name, name)).__version__
        except Exception as exc:                  # noqa: BLE001
            bad.append(f'{name:13s} not importable ({type(exc).__name__}), '
                       f'requirements.txt pins {want}')
            continue
    if have.split('+')[0] != want:                # torch wheels add a +cuXXX suffix
        bad.append(f'{name:13s} {have:16s} requirements.txt pins {want}')

if bad:
    print('WARNING: this environment is not the one the reference was computed with:')
    for line in bad:
        print('  ' + line)
    print('  The generated pairs, and with them the selected multipliers, are likely')
    print('  to differ from reference/bandwidth.json.  `pip install -r requirements.txt`')
    print('  installs the pinned set; the scoring is checked separately below and does')
    print('  not depend on these versions.  See "Reading the comparison" in README.md.')
else:
    print('environment matches requirements.txt')
PYEOF

if [ "${1:-}" = "--score-only" ]; then
  shift
  "$PY" score_reference_pairs.py --jobs "$JOBS" "$@"
  exit 0
fi

RERUN="$(mktemp -t gdeci-bandwidth-rerun-XXXXXX.json)"
"$PY" select_bandwidth.py --jobs "$JOBS" --out "$RERUN" \
      --save-pairs selection_pairs.npz
echo
"$PY" compare_to_reference.py --new "$RERUN" --new-pairs selection_pairs.npz
echo
"$PY" score_reference_pairs.py --jobs "$JOBS"
echo
echo "the rerun is at $RERUN"
echo "to adopt it as the repository's frozen multipliers: cp \"$RERUN\" ../bandwidth.json"
