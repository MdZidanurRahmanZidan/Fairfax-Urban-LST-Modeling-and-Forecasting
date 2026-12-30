#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
src=$(realpath "${1:?Provide folder containing the two raw ZIP exports}")
workers=${2:-2}
mkdir -p plots more paper results runs
python check.py "$src"
bash run_trees.sh "$workers"
python neural.py "$workers"
python summarize.py
python verify.py
python uncertainty.py
python audit.py
python repeat.py "$workers" full neighbors coords point
python rerun.py "$workers"
python calibration.py "$workers"
python diagnose.py
python effects.py
python scenario_nn.py
python control.py
python synth.py effects interval repeat
python comparisons.py scenario
python outlook.py "$src"
python graphics.py
python graphics.py extras
python paper_report.py
python validate_results.py
