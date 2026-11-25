#!/bin/bash
# Figure 1: inference time, accuracy ranking and Pareto panels.
#
# The R baselines (QCCD, RESIT, CAM, GRCI) need the packages installed by
# baselines/setup_r_baselines.sh into the gdeci-r conda env; the system Rscript
# on PATH does not have them, so point the benchmark at the env's Rscript.
if [ -z "${GDECI_RSCRIPT:-}" ]; then
  for c in "$HOME/anaconda3/envs/gdeci-r/bin/Rscript" \
           "$HOME/miniconda3/envs/gdeci-r/bin/Rscript"; do
    [ -x "$c" ] && { export GDECI_RSCRIPT="$c"; break; }
  done
fi

python make_benchmark_figures.py --include-accuracy-ranking --include-pareto --budget 120 "$@"
