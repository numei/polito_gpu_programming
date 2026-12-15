#!/usr/bin/env bash
# Run from the repository root. Override the executable with the first argument.
set -euo pipefail
cpu=${1:-./build/lbvh_cpu}
mkdir -p datasets results
for scene in uniform clustered high-overlap; do
    for n in 1000 10000 100000; do
        echo "Checking $scene, N=$n" >&2
        "$cpu" --scene "$scene" --n "$n" --seed 42 --runs 5 --order morton \
            --save-scene "datasets/${scene}_${n}_42.csv" --verify
    done
done | awk 'NR == 1 || !/^scene,/' > results/cpu.csv
cat results/cpu.csv
