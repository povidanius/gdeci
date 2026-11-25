"""The frozen GDECI bandwidth multipliers, read from bandwidth.json.

`select_bandwidth.py` writes bandwidth.json once, from synthetic Causal Discovery
Toolbox pairs that share nothing with the benchmarks; every other script reads
the multipliers from here instead of carrying its own copy:

    from bandwidth_config import load_multiplier
    M_RANK = load_multiplier('rank')     # GDECI, rank transform T_unif
    M_STD = load_multiplier('std')       # GDECI^std_avg, standardization T_std

The repository keeps exactly one bandwidth file, `bandwidth.json` at the repository
root.  It is the only one any script reads, and the only one `select_bandwidth.py`
writes: a copy of this module that sits in a subfolder (the `bandwidth_selection/`
replication package) resolves to the parent folder's file, so a selection started
there regenerates the same single file rather than a second copy of its own.  Set
GDECI_BANDWIDTH_JSON to read and write a different file, e.g. for a sensitivity run.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = ('rank', 'std')

# The multipliers of the earlier selection, which the per-pair results committed
# before bandwidth.json existed were computed with.  Only used to decide whether
# such a stale result file may still be compared against; never used to score.
LEGACY_MULTIPLIERS = {'rank': 0.07362, 'std': 0.05535}

# Where the one file is looked for: this folder, then the parent, so the copy of
# this module inside bandwidth_selection/ finds the repository's file.  The first
# of these is also where a selection writes when no file exists yet.
SEARCH_PATH = (os.path.join(HERE, 'bandwidth.json'),
               os.path.join(os.path.dirname(HERE), 'bandwidth.json'))


def bandwidth_path():
    """The single frozen bandwidth file: what every script reads and writes."""
    override = os.environ.get('GDECI_BANDWIDTH_JSON')
    if override:
        return override
    for path in SEARCH_PATH:
        if os.path.exists(path):
            return path
    return SEARCH_PATH[0]          # nothing frozen yet; reported on read, written on write


# The write target of select_bandwidth.py --out, resolved once at import: the
# existing file if there is one, so a rerun regenerates it instead of adding a copy.
DEFAULT_PATH = bandwidth_path()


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
