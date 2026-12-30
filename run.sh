#!/usr/bin/env bash
# Release wrapper. Keep independent experiments in separate working directories.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
RAW=$(realpath "${RAW:-raw}")
W=$ROOT/work
S=$ROOT/src
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
workers=${WORKERS:-2}
mkdir -p "$W"
case "${1:-help}" in
  check|core|spatial|extensions|forecast) (cd "$RAW" && sha256sum -c "$ROOT/raw.sha256");;
  *) echo 'Usage: bash run.sh {check|core|spatial|extensions|forecast}'; exit 2;;
esac
if [[ "$1" == core || "$1" == forecast || "$1" == spatial ]]; then
  target=$1; if [[ "$target" == core ]]; then target=study; fi
  if [[ -e "$W/$target" ]]; then echo "Use a clean work/$target or resume inside it with the original scripts." >&2; exit 1; fi
fi
case "$1" in
 check)
  mkdir -p "$W/check"
  (cd "$W/check" && python "$S/core/check.py" "$RAW" && python "$ROOT/tools/samples.py");;
 core)
  cp -r "$S/core" "$W/study"
  (cd "$W/study" && bash run_analysis.sh "$RAW" "$workers");;
 spatial)
  cp -r "$S/spatial" "$W/spatial"
  python tools/base.py "$W/study/paper/seed_predictions.csv.gz" "$W/spatial/base.csv.gz"
  (cd "$W/spatial" && bash reproduce.sh "$RAW" "$workers");;
 extensions)
  cd "$W"
  cp "$S/scenario/summarize8.py" .
  cp "$S/sens/yearly.py" "$S/scenario/sensitivity.py" "$S/matching/"*.py study/
  ln -sf "$RAW"/Fairfax_UrbanHeat_Research-20261211T160056Z-1-001.zip study/
  (cd study && python yearly.py && python sensitivity.py)
  python summarize8.py
  python -m zipfile -c Fairfax_Scenario_Checks.zip scenario_means.csv scenario_sites.csv.gz
  (cd study && python match.py && python score.py);;
 forecast)
  cp -r "$S/forecast" "$W/forecast"
  cd "$W/forecast"
  mkdir -p runs future
  python check.py "$RAW"
  python forecast.py
  python evaluate.py
  python verify_scores.py
  python future.py
  python outlook_summary.py;;
esac
