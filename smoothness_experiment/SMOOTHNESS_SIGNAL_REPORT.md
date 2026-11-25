# Does the GDECI positive-bandwidth part carry causal signal?

## Design

All 1,899 pairs from 13 benchmarks,
unnormalized Laplacian `L = D - W`, frozen rank-space multiplier `m = 0.1821`.
`Delta_sigma = E_sigma/M_sigma` (self-loops included in `M`) is evaluated at
`s = sigma/sigma_0` in `0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0`, and
`Delta_sigma = B + a*sigma` is fitted on `s` in `0.1, 0.2, 0.3, 0.4, 0.5`.
The intercept estimates `E Var(V|U)`; the frozen score minus the intercept estimates the
positive-bandwidth component. Ties are broken at random with seeds 0-9 as in Table 1(b), and
accuracies are means over the seeds; paired counts and McNemar tests use seed 0. Decisions
are strict (`forward < reverse`); causal labels are used only for scoring. At `s = 0.1` the
lag bandwidth is h = 5.34 (n = 1000), 8.01 (n = 1500).

Cross-checks: full score vs Table 1(b) (`per_pair.csv:unif_correct`): 0 mismatches over 1899 pairs.

## Primary result (linear in sigma, s = 0.1..0.5)

| | conditional-variance component | positive-bandwidth component alone | full GDECI |
|---|---:|---:|---:|
| all 1,899 pairs | 0.694 | 0.526 | 0.736 |
| macro, 12 synthetic suites | 0.740 | 0.529 | 0.780 |
| Tuebingen, weighted | 0.625 | 0.461 | 0.707 |

Over all 1,899 pairs, adding the positive-bandwidth component
corrected **200** decisions and spoiled **121**
(net +79; exact McNemar
`p = 1.22e-05`, seed 0; means over seeds
201.1 and 121.4), split as
188 against 115 on the 1,800 synthetic pairs
and 12 against 6 on Tuebingen. Pooled accuracy changed by
+0.042 (stratified bootstrap 95% CI
[+0.024, +0.060]) and the 12-suite macro
accuracy by +0.039 ([+0.019, +0.059]).
The gain was positive on 7 of the 13 suites,
negative on 4 and zero on 2 (one-sided sign test
`p = 0.274`; over the 12 synthetic suites alone,
6/4/2, `p = 0.377`).
McNemar treats pairs as independent; the bootstrap resamples pairs within suites.

## Accuracy of the full score vs bandwidth (`ablation_v2` cross-checks s >= 0.2)

| s | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled 1899 | 0.704 | 0.712 | 0.724 | 0.731 | 0.734 | 0.733 | 0.734 | 0.733 | 0.735 | 0.736 |
| macro-12 | 0.752 | 0.759 | 0.769 | 0.774 | 0.780 | 0.779 | 0.781 | 0.778 | 0.781 | 0.780 |
| Tuebingen | 0.655 | 0.675 | 0.675 | 0.683 | 0.693 | 0.689 | 0.685 | 0.698 | 0.704 | 0.709 |

## Per dataset (linear in sigma)

| benchmark | conditional variance | positive-bandwidth alone | full | corrections | spoils |
|---|---:|---:|---:|---:|---:|
| AN | 1.000 | 0.190 | 1.000 | 0 | 0 |
| AN-s | 0.680 | 0.770 | 0.930 | 27 | 2 |
| LS | 1.000 | 0.280 | 1.000 | 0 | 0 |
| LS-s | 0.850 | 0.620 | 0.800 | 4 | 9 |
| MN-U | 0.850 | 1.000 | 1.000 | 15 | 0 |
| SIM | 0.610 | 0.500 | 0.640 | 13 | 10 |
| SIM-c | 0.640 | 0.530 | 0.660 | 8 | 6 |
| SIM-G | 0.640 | 0.450 | 0.590 | 11 | 16 |
| SIM-ln | 0.790 | 0.400 | 0.780 | 8 | 9 |
| Cha | 0.497 | 0.440 | 0.479 | 25 | 31 |
| Multi | 0.520 | 0.713 | 0.663 | 46 | 3 |
| Net | 0.807 | 0.450 | 0.815 | 31 | 29 |
| Tuebingen | 0.653 | 0.447 | 0.709 | 12 | 6 |

## Sensitivity to the fit window (linear in sigma, k smallest bandwidths)

| k (s <= ) | conditional variance | positive-bandwidth alone | corrections | spoils | McNemar p | median R^2 |
|---|---:|---:|---:|---:|---:|---:|
| 3 (s <= 0.3) | 0.692 | 0.545 | 209 | 123 | 2.73e-06 | 0.956 |
| 4 (s <= 0.4) | 0.694 | 0.535 | 204 | 123 | 8.77e-06 | 0.934 |
| 5 (s <= 0.5) | 0.694 | 0.526 | 200 | 121 | 1.22e-05 | 0.925 |
| 6 (s <= 0.6) | 0.698 | 0.523 | 191 | 117 | 2.94e-05 | 0.925 |
| 7 (s <= 0.7) | 0.700 | 0.519 | 187 | 120 | 0.000156 | 0.931 |
| 8 (s <= 0.8) | 0.701 | 0.511 | 182 | 117 | 0.000204 | 0.938 |
| 9 (s <= 0.9) | 0.703 | 0.508 | 181 | 119 | 0.000411 | 0.946 |
| 10 (s <= 1.0) | 0.705 | 0.503 | 173 | 116 | 0.000955 | 0.954 |

## Sensitivity to the extrapolation

| specification | conditional variance | positive-bandwidth alone | full | corrections | spoils | McNemar p | pooled change [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---|
| sigma_linear | 0.694 | 0.526 | 0.736 | 200 | 121 | 1.22e-05 | +0.042 [+0.024, +0.060] |
| sigma_quadratic | 0.693 | 0.552 | 0.736 | 213 | 130 | 8.67e-06 | +0.043 [+0.024, +0.062] |
| sigma2_linear | 0.707 | 0.517 | 0.736 | 165 | 109 | 0.000859 | +0.029 [+0.012, +0.046] |
| pilot | 0.704 | 0.528 | 0.736 | 175 | 112 | 0.00024 | +0.032 [+0.015, +0.050] |

Diagnostics (seed 0, linear fit): 3 negative
positive-bandwidth components and 30 negative /
0 above-1/12 intercepts out of
3798 directional estimates (range
[-0.0008174, 0.0818]); median fit
R^2 0.9252. Nothing is clipped.

Caveats. With the self-loops included, `M_sigma` exceeds the off-diagonal edge mass by
roughly the factor `1 + 1/(sqrt(2 pi) h)`, which is not linear in sigma; at `s = 0.1` the lag
bandwidth is only 5.3 grid steps at n = 1000, 8.0 grid steps at n = 1500. Both affect the intercept, and hence the split into
the two components, but not the full score. `ablation_v2/` reports the same decomposition
with `E/(M - n)` and an `h >= 5` window for comparison.

## Artifacts

- `figures/smoothness_accuracy.pdf`: component accuracy by benchmark, macro-12 and
  pooled over all pairs.
- `figures/smoothness_bandwidth_path.pdf`: accuracy of the full score vs bandwidth.
- `figures/smoothness_decision_changes.pdf`: corrected and spoiled decisions (seed 0).
- `results/smoothness_signal_per_pair.csv`: one row per pair (seed-0 scores and components,
  plus `*_mean` correctness averaged over tie seeds).
- `results/smoothness_signal_paths.csv`: bandwidth-path scores per tie seed (input of
  `--reuse-results`).
- `results/accuracy_vs_sigma.csv`, `results/smoothness_signal_summary.json`.
