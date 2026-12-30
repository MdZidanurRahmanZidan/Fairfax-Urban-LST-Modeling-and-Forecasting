#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RAW="$(realpath "$1")"
WORKERS="${2:-2}"
python check.py "$RAW"
ln -sf ../grid15.npy ../history.npy ../coverage.csv ../networks.py far/
python distances.py
python benchmark.py
python trees.py "$WORKERS" 15
python neural.py "$WORKERS" SpatialAttention-LSTM ResNet-Transformer
python assess.py
(cd far && python trees.py "$WORKERS" 15 && python neural.py "$WORKERS" SpatialAttention-LSTM ResNet-Transformer && python assess_far.py)
python compare.py
