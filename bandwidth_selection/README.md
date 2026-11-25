# GDECI bandwidth selection: replication package

This folder runs on its own and reruns the selection of the GDECI bandwidth
multipliers `m` on any machine. It also compares the result with the reference run.
It needs nothing else from the repository and reads no benchmark data:
`loci/data/` and `pairs/` are never touched.

The repository keeps **one** bandwidth file, `../bandwidth.json` at the repository root.
Every script reads it through `bandwidth_config.py` (`GDECI_BANDWIDTH_JSON` points them
at another file), and `select_bandwidth.py` writes exactly it - started here or at the
root, `--out` defaults to that one file, so a selection regenerates it instead of adding
a second copy. `run.sh` deliberately does not: it sends its rerun to a temporary file and
compares that against the frozen one, so replicating never silently changes what the
benchmarks score with. It prints the temporary path at the end; copying it over
`../bandwidth.json` adopts it, and invalidates every result computed with the previous
multipliers.

    sigma = m * median_{i<j} |z_i - z_j|      (recomputed per pair and direction)

Following Section 5.3 of the paper, `m` is chosen by maximizing orientation
accuracy on 300 cause-effect pairs generated with the Causal Discovery Toolbox
(CDT). The pairs are generated fresh, so they are disjoint from every benchmark.
One multiplier is selected for each preprocessing:

| key | method | preprocessing | scored with |
|---|---|---|---|
| `rank` | GDECI | rank transform T_unif, random tie-breaks, seeds 0-9 | `lap_nlogn.score` (O(n log n)) |
| `std` | GDECI^std_avg | standardization T_std | `laplacian_causality._energy_and_mass` (dense) |

## Reference result

From `../bandwidth.json`. The selection was first run on 2026-10-23 and has since been
reproduced bit for bit on a second machine (see **What a bit-identical rerun needs**):

| | selected `m` | accuracy | `m` within 1 pp | `m` within 2 pp | old `m` (accuracy) |
|---|---|---|---|---|---|
| rank | **0.1821** | 0.807 | 0.1715 - 0.2052 | 0.1476 - 0.2456 | 0.07362 (0.747) |
| std  | **1.238**  | 0.673 | 1.202 - 2.0     | 0.9745 - 2.0    | 0.05535 (0.540) |

**Selection settings** (the `select_bandwidth.py` defaults):

- **Pairs:** 300 pairs, 1000 points each, generation seed 0.
- **Mechanisms:** CDT's seven mechanisms in turn (`linear`, `polynomial`, `sigmoid_add`,
  `sigmoid_mix`, `gp_add`, `gp_mix`, `nn`), 43/43/43/43/43/43/42 pairs.
- **CDT generator settings:** default noise (`normal_noise`, `noise_coeff=0.4`), default cause (`gmm_cause`),
  `rescale=True`.
- **Seeding:** each pair is seeded on its own with
  `SeedSequence([seed, pair index, attempt])`, which seeds `random`, `numpy.random` and `torch`.
  The result therefore does not depend on `--jobs`.
- **Grid:** 201 log-spaced multipliers from 0.005 to 2.0, rounded to 4 significant digits.
  Each value is about 3.2% larger than the previous one.
- **Selection rule:** take the highest accuracy, counting ties in the score as errors. If several
  neighbouring grid points tie for the highest accuracy, take the middle one.
- **Reproducibility checks:** on the reference machine, a second full run gave bit-identical pairs, curves
  and multipliers. The folder copied outside the repository gives the same result as
  the in-repository code.

## How to replicate

```bash
python -m venv venv && . venv/bin/activate        # Python 3.9 was used for the reference
pip install -r requirements.txt
./run.sh                                          # ~15 min on 8 cores
```

`run.sh` does five things:
1. Exports `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`, so the run does not
   depend on the caller's shell (see **What a bit-identical rerun needs** below).
2. Writes `environment_new.txt`, and warns if the installed versions are not the ones
   `requirements.txt` pins. Compare the file with `reference/environment.txt`. The three
   thread variables read `1` here against `(unset)` there; that one is expected, and not a
   difference in what was computed: the reference shell did not export them, so the
   scripts' own `os.environ.setdefault` applied instead - the same single-threaded run.
3. Runs `select_bandwidth.py` with `--out` pointed at a temporary file, and `--save-pairs
   selection_pairs.npz` in this folder. The frozen `../bandwidth.json` is left alone.
4. Runs `compare_to_reference.py`, which compares the software versions, then the generated pairs
   pair by pair for each mechanism, then the accuracy curves and the selected `m`.
5. Runs `score_reference_pairs.py`, which scores the **reference pairs** with this machine's code.
   This separates scoring from generation.

To check only the scoring, which takes about a minute: `./run.sh --score-only`. Further
arguments are passed on, so `./run.sh --score-only --std` adds the dense standardized
score (~15 min).

### What a bit-identical rerun needs

The selection has two stages, and only the first is fragile:

- **Scoring** is portable. On the reference pairs **both** scores reproduce the reference
  accuracy curves exactly - all 201 grid points, so the same `m` = 0.1821 and
  `m` = 1.238 - under Python 3.7 with scikit-learn 1.0.2, numpy 1.21, scipy 1.7 and
  torch 1.13, an environment in which every *generated* pair differs. This is what
  `score_reference_pairs.py` checks, and it is the stage the reported numbers depend on.
  The dense standardized score is left out of the default run only because it takes
  15 minutes; `./run.sh --score-only --std` adds it.
- **Pair generation** goes through CDT, which draws from numpy's *global* `RandomState`.
  Everything that changes how many draws a step consumes, or the arithmetic of a draw,
  changes the pairs. Two conditions therefore have to hold:

  1. **The versions of `requirements.txt`**, scikit-learn above all: CDT's default cause
     generator `gmm_cause` calls `GaussianMixture(4, 'spherical').fit(...)`, which draws
     from the global stream during its k-means initialisation. scikit-learn 1.0.2 and
     1.6.1 consume a different number of draws there, so the stream is at a different
     position for every later draw of the pair - the very first cause variable already
     differs, and with it all 300 pairs. `run.sh` now warns about this before spending
     the 15 minutes. The interpreter itself is not what matters: Python 3.9.25 and 3.11.16
     both reproduce the reference pairs with these versions.
  2. **One BLAS/OpenMP thread per process.** With several threads, the SVD in CDT's
     Gaussian-process mechanisms takes a different reduction order, and `gp_add` and
     `gp_mix` - 86 of the 300 pairs - come out different, well above rounding level,
     while the other five mechanisms are unaffected. It is deterministic rather than
     flaky: repeated runs at the same thread count give the same pairs. `run.sh` exports
     the three thread variables, and the Python scripts set them with
     `os.environ.setdefault` before importing numpy, which covers running them directly -
     but `setdefault` yields to a value already exported in the shell, so an inherited
     `OMP_NUM_THREADS=8` is the one way left to get the 86 pairs wrong. Prefer `run.sh`.

If the versions cannot be matched, `./run.sh --score-only --std` rescores the frozen
`reference/selection_pairs.npz` and recovers both multipliers from them exactly. That is
the check that does not depend on generation at all, and it has been run on a deliberately
mismatched environment (the Python 3.7 set above): both curves came out bit for bit.

### In the Docker image

The repository's `Dockerfile` builds this folder's environment as a venv of its own, at
`/opt/bandwidth-venv`, because the versions pinned here contradict the ones the rest of the
image needs (`numpy` 2.0.2 against the `numpy<2` that `loci/requirements.txt` asks for, and
`torch` 2.8.0 against the 2.5.1 the benchmark timings are measured with).  So from the
repository root:

```bash
docker build -t gdeci .
docker run --rm gdeci bandwidth-selection --score-only   # scoring only, ~1 min
docker run --rm gdeci bandwidth-selection                # the full selection, ~15 min
```

`bandwidth-selection` is a wrapper that runs `run.sh` here with `PYTHON` pointed at that venv;
`$GDECI_BANDWIDTH_PYTHON` is the interpreter itself, for running a single script
(`$GDECI_BANDWIDTH_PYTHON select_bandwidth.py --help`).  `--build-arg
WITH_BANDWIDTH_SELECTION=0` leaves the venv out of the image.

A `--rm` container discards what the run writes, so bind-mount a directory to keep
`selection_pairs.npz` and the rerun record:

```bash
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD/out:/workspace/bandwidth_selection" gdeci \
       bandwidth-selection
```

The venv is built on the image's Python 3.11, not on the reference's 3.9.25: both reproduce
`../bandwidth.json` bit for bit, so the interpreter is not what the draw depends on.

### Reading the comparison

| pairs (step 4) | reference pairs rescored (step 5) | meaning |
|---|---|---|
| identical | MATCH | exact replication |
| different | MATCH | **generation** differs; the GDECI score is the same. Two causes have been observed, both in section 1 or in the thread variables of the environment report: (a) **other library versions**, scikit-learn first of all (see **What a bit-identical rerun needs**) - with scikit-learn 1.0.2 / numpy 1.21 / torch 1.13 / Python 3.7 every pair differs and the selection returns `m` = 0.3314, at the same 0.807 accuracy; (b) **more than one BLAS thread**, which changes the 86 `gp_add` and `gp_mix` pairs and nothing else, through the SVD those mechanisms sample with. Neither the CPU nor the interpreter has been seen to matter on its own: with the pinned versions and one thread the 300 pairs came out identical on an i7-7700K (kernel 6.8, glibc 2.35) and an i7-4790K (kernel 4.15, glibc 2.31), on Python 3.9.25 and 3.11.16, with the CPU and the CUDA torch wheel, and with and without a GPU on the host |
| any | DIFFERS | the **score** itself differs, which is a real problem worth investigating |

## How stable is the selected `m`? (important)

The accuracy curve of the rank score is **flat**. Over the 300 reference pairs it
stays between 0.74 and 0.81 for m from about 0.03 to 0.37. With 300 pairs the
standard error of an accuracy is about 2.3 pp. The position of the maximum
therefore depends on which 300 pairs happen to be drawn. `seed_variability.py`
repeats the selection for 10 generation seeds, with the same code and the same machine
(`reference/seed_variability_rank.txt`):

| generation seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| selected rank `m` | 0.1821 | 0.2608 | 0.1476 | 0.3967 | 0.2608 | 0.1664 | 0.1715 | 0.3626 | 0.2608 | 0.1933 |

- The selected value ranges from 0.148 to 0.397 (median 0.227). A value near 0.33 is
  therefore what a different set of 300 pairs can produce, for example one drawn with
  other library versions. It does not mean the code is different.
- With all 3000 pairs pooled, the selected `m` is 0.1933 (accuracy 0.807). Accuracy is within 1 pp
  of that for m from 0.139 to 0.285, and within 2 pp for m from 0.113 to 0.374.
- On the pooled curve, accuracy is 0.804 at m = 0.1821, 0.790 at m = 0.33 and 0.780
  at m = 0.074. Over a 4.5-fold range of `m`, the score loses less than 3 pp on the
  synthetic pairs.
- A bootstrap over the pairs of a single draw (seed 0) gives a much narrower spread
  (90% of selections are between 0.15 and 0.25). It understates the variability,
  because every resample reuses the same pairs. The seed-to-seed spread above is the
  relevant one.

For reporting only (this played no part in the selection), the rank GDECI on
Tuebingen-99 with tie seeds 0-9 gives:

| m | unweighted | weighted |
|---|---|---|
| 0.07362 (old; reproduces the paper's 0.684 / 0.678) | 0.684 | 0.678 |
| 0.1821 | 0.709 | 0.707 |
| 0.33 | 0.678 | 0.640 |

## Files

| file | what it is |
|---|---|
| `select_bandwidth.py` | the selection (verbatim copy of the repository's file) |
| `bandwidth_config.py`, `lap_nlogn.py`, `laplacian_causality.py` | the modules it imports (verbatim copies) |
| `compare_to_reference.py` | compares a rerun (`--new`) with the frozen `../bandwidth.json`: versions (including the ones only the environment reports record, such as scikit-learn), then the pairs, then the curves |
| `score_reference_pairs.py` | rescores the saved pairs with this machine's code, against the curves in `../bandwidth.json` (`--std` adds the dense score, ~15 min) |
| `seed_variability.py` | the selection repeated over generation seeds (rank score) |
| `environment_report.py` | versions, BLAS/LAPACK, CPU and md5 of the code |
| `run.sh` | runs all of the above in order, with the BLAS threads pinned and a version check first |
| `requirements.txt` | exact package versions of the reference run |
| `../bandwidth.json` | **the one bandwidth file**: multipliers, full accuracy curves for both scores, per-mechanism accuracy, settings, versions. Written by `select_bandwidth.py`, read by every script through `bandwidth_config.py`, and the baseline both comparison scripts here check against |
| `reference/selection_pairs.npz` | the 300 pairs of the first run (`cause`, `effect`, `mechanism`), kept so the scoring can be checked without regenerating them; a rerun here writes its own `selection_pairs.npz`, which came out bit-identical to these |
| `reference/seed_variability_rank.npz`, `.txt` | per-pair rank accuracy over the grid for seeds 0-9, and the summary |
| `reference/environment.txt` | the first run's machine, library versions and script md5s, compared against `environment_new.txt` |

md5 of the main script: `select_bandwidth.py` = `d2856efc469949a3d3eb3a8f013aad25`
(all scripts are listed in `reference/environment.txt`).

The code that produces the result - `select_bandwidth.py`, `lap_nlogn.py`,
`laplacian_causality.py`, `bandwidth_config.py` - is unchanged since the reference run, so
those four md5s still match `reference/environment.txt`. `run.sh` and
`compare_to_reference.py` were revised afterwards, to pin the BLAS threads, to check the
installed versions before the run and to compare scikit-learn as well; their md5s in
`environment_new.txt` therefore differ from the reference's, and the recorded result does
not depend on them.
