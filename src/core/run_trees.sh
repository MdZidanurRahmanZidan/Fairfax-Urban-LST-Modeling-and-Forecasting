set -eu
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
for size in 15 9 5
do
    python trees.py "$1" "$size" > "trees$size.log" 2>&1
done
