# GDECI against a bandwidth-free zero-bandwidth baseline

Frozen multiplier `m = 0.1821`; all 1,899 pairs; tie seeds 0-9 as in
Table 1(b). Cross-check of GDECI against Table 1(b): {'matched_pairs': 1899, 'mismatches': 0}.
The analysis plan is fixed in the docstring of `run_zero_bandwidth_baseline.py`.

The primary baseline R_1 (Rice) is the h -> 0 limit of GDECI's own score at the same n:
it compares `1/(2(n-1)) sum (z_(i+1) - z_i)^2` of the effect sorted by the cause, with no
bandwidth, fit or extrapolation. R_2, R_3 are lower-variance difference estimators
(Hall, Kay & Titterington 1990), reported as sensitivity. R_4 (added 2026-11-19) is the
cyclic rank estimator of Gamboa et al. (2022, Eqs. 16-17): `1/(2n) sum (z_(i+1 mod n) - z_i)^2`
on the same ordered ranks, i.e. R_1 with the chain closed, `((n-1)/n) R_1 + (z_n - z_1)^2/(2n)`.

## Accuracy

| | GDECI | R_1 (Rice) | R_2 (HKT) | R_3 (HKT) | R_4 (Gamboa et al., cyclic) | B (extrapolated, ablation) |
|---|---:|---:|---:|---:|---:|---:|
| pooled, 1,899 pairs | 0.736 | 0.670 | 0.683 | 0.692 | 0.683 | 0.694 |
| macro, 12 synthetic | 0.780 | 0.706 | 0.717 | 0.726 | 0.724 | 0.740 |
| Tuebingen | 0.709 | 0.610 | 0.669 | 0.676 | 0.616 | 0.653 |
| Tuebingen, weighted | 0.707 | 0.562 | 0.646 | 0.678 | 0.563 | 0.625 |

## GDECI minus each baseline

| baseline | pooled diff [95% CI] | macro-12 diff [95% CI] | suite perm. p | suites W/L/T | seed-0 discordant (McNemar) | seed-mean W:L (sign test) |
|---|---|---|---:|---:|---|---|
| R_1 (Rice) | +0.066 [+0.046, +0.086] | +0.074 [+0.050, +0.098] | 0.0625 | 7/3/2 | 286:156 (p = 6.4e-10) | 309:177 (p = 2.3e-09) |
| R_2 (HKT) | +0.053 [+0.034, +0.072] | +0.062 [+0.041, +0.084] | 0.0156 | 8/1/3 | 231:129 (p = 8.4e-08) | 248:147 (p = 4.2e-07) |
| R_3 (HKT) | +0.044 [+0.025, +0.062] | +0.053 [+0.032, +0.075] | 0.0391 | 7/2/3 | 213:129 (p = 6.5e-06) | 231:149 (p = 3e-05) |
| R_4 (Gamboa et al., cyclic) | +0.053 [+0.033, +0.073] | +0.056 [+0.034, +0.079] | 0.119 | 6/4/2 | 262:158 (p = 4.4e-07) | 287:179 (p = 6.4e-07) |

Primary result (GDECI vs R_1): macro +0.074
[+0.050, +0.098],
pooled +0.066
[+0.046, +0.086],
suite-level permutation p = 0.0625,
McNemar p = 6.4e-10.

## Per suite (accuracy, mean over tie seeds)

| benchmark | pairs | GDECI | R_1 (Rice) | R_2 (HKT) | R_3 (HKT) | R_4 (Gamboa et al., cyclic) | B (extrapolated, ablation) | GDECI - R_1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AN | 100 | 1.000 | 0.990 | 1.000 | 1.000 | 0.990 | 1.000 | +0.010 |
| AN-s | 100 | 0.930 | 0.530 | 0.630 | 0.660 | 0.550 | 0.680 | +0.400 |
| LS | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 |
| LS-s | 100 | 0.800 | 0.720 | 0.760 | 0.780 | 0.760 | 0.850 | +0.080 |
| MN-U | 100 | 1.000 | 0.740 | 0.830 | 0.830 | 0.830 | 0.850 | +0.260 |
| SIM | 100 | 0.640 | 0.650 | 0.620 | 0.590 | 0.650 | 0.610 | -0.010 |
| SIM-c | 100 | 0.660 | 0.670 | 0.610 | 0.640 | 0.690 | 0.640 | -0.010 |
| SIM-G | 100 | 0.590 | 0.590 | 0.590 | 0.590 | 0.590 | 0.640 | +0.000 |
| SIM-ln | 100 | 0.780 | 0.760 | 0.720 | 0.750 | 0.790 | 0.790 | +0.020 |
| Cha | 300 | 0.479 | 0.521 | 0.513 | 0.517 | 0.517 | 0.497 | -0.042 |
| Multi | 300 | 0.663 | 0.523 | 0.550 | 0.543 | 0.547 | 0.520 | +0.140 |
| Net | 300 | 0.815 | 0.777 | 0.787 | 0.817 | 0.770 | 0.807 | +0.038 |
| Tuebingen | 99 | 0.709 | 0.610 | 0.669 | 0.676 | 0.616 | 0.653 | +0.099 |

## R_4 against R_1: does the endpoint convention matter?

R_4 and R_1 choose different directions on 40 of 1,899 pairs at tie seed 0 (AN-s 2, LS-s 4, MN-U 9, SIM 2, SIM-c 2, SIM-G 2, SIM-ln 5, Cha 2, Multi 7, Net 2, Tuebingen 3). After averaging over tie seeds, 60 pairs have a different score. Among the seed-0 disagreements R_4 alone is right on 33 and R_1 alone on 7 (McNemar p = 4.2e-05).

Caveat. R_1 has a higher variance than a smoothed estimate, so a gain of GDECI over R_1
combines the population effect of sigma > 0 (degree weighting and the smoothness term)
with lower estimation variance. R_2 and R_3 reduce the variance part without any
bandwidth.
