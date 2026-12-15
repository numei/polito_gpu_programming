# GPU broad-phase collision detection with LBVH

Shared C++17 modules for the [PoliTo GPU Programming project](LBVH_Collision_Detection_Proposal.pdf).
The single-threaded CPU LBVH is the performance baseline. An exhaustive AABB check
provides the reference set of overlapping object pairs.

The [construction and traversal interface](docs/tree_contract.md) lets both students
start independently. The CPU builder produces a tree that can be uploaded for
traversal. Either GPU builder can later populate the same arrays directly.
CUDA implementations of C1, C2, T1 and T2 are separate project milestones.

## Build and check

Use CMake 3.18+ and a C++17 standard library with floating-point
`std::from_chars` support. The default build has no CUDA dependency.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/lbvh_cpu --verify
```

The default run uses 1,000 uniform boxes, seed 42, Morton-ordered queries and
five measured runs. It should return **432 pairs**. With `--verify`, the complete
pair set must match the exhaustive check or the command fails.

## Reproduce the benchmark scenes

```sh
./scripts/benchmark_cpu.sh
```

The script generates the nine CSVs in `datasets/`, verifies each full pair set
and writes the local measurements to `results/cpu.csv`. It replaces these generated
files on reruns. Both directories are ignored by Git. The exhaustive check does
4,999,950,000 pair tests for each 100,000-box input.

| Seed 42 | 1,000 boxes | 10,000 boxes | 100,000 boxes |
| --- | ---: | ---: | ---: |
| `uniform` | 432 | 4,605 | 47,384 |
| `clustered` | 2,804 | 32,401 | 360,529 |
| `high-overlap` | 22,473 | 261,814 | 2,884,604 |

The [generator](src/dataset.cpp) uses MT19937 draws on a 24-bit integer grid.
It clips each axis to [0, 1]. With `k = ceil(cbrt(N))`, nominal half-sizes range
from `1/(8k)` to `3/(8k)`. Clustered centers lie in eight subcubes. The dense
scene uses uniform centers and four times the half-sizes. Scaling with N limits
the growth of the expected number of neighbors per object.

To share a specific scene or replay a traversal, use the same CSV on both machines.

```sh
./build/lbvh_cpu --scene clustered --n 10000 --seed 42 --save-scene build/boxes.csv --verify
./build/lbvh_cpu --input build/boxes.csv --order input --pairs build/pairs.csv --verify
./build/lbvh_cpu --scene high-overlap --n 100000 --runs 7 --count-only
```

- Input CSV uses the header `id,min_x,min_y,min_z,max_x,max_y,max_z`. IDs start at
  zero and must match row order. Bounds must be finite and ordered. Coordinates
  outside the generator's unit cube are valid.
- `--order input` queries in original ID order. `--order morton` uses leaf ranks
  and skips already covered subtrees. Both produce the same pairs. The optional
  `--pairs` CSV is sorted by `i,j` with `i < j`. Touching counts as overlap.
- `--count-only` skips pair storage. It is incompatible with `--verify` and
  `--pairs`. An all-overlapping scene has N(N−1)/2 pairs. Use the same output
  mode for every implementation in a speedup comparison.

## Reading the timings

One warm-up precedes the measured runs. The CSV reports separate medians for
build, query and total pipeline time in milliseconds. Each pipeline sample
covers both stages in the same run. Build includes input checks, scene bounds,
Morton coding, sorting, topology and node bounds. Query includes result
allocation and writes in full mode. The metrics exclude scene generation,
CSV I/O, tree validation, brute force and pair comparison.

Throughputs use N divided by the corresponding median time in seconds.
Each stack pop counts as a node visit, including a rejected subtree.
The tree is validated during warm-up. The `verified` column records whether
the final measured pair set also passed exhaustive comparison.

## Optional CUDA handoff check

On a CUDA machine with NVCC, Thrust and a compatible GPU, select the target
architecture for that machine. For example, on a V100 run

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DLBVH_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
```

The additional [device test](tests/device_tree_test.cu) uploads a CPU tree,
reads its links and Morton order on the device, writes an independent set
of output buffers, then downloads and validates the result. For integration,
link the `lbvh` target and use [DeviceTree](include/lbvh/device_tree.cuh) from
a CUDA C++17 translation unit.
