# GPU broad-phase collision detection with LBVH

Shared C++17 modules for the [PoliTo GPU Programming project](LBVH_Collision_Detection_Proposal.pdf).
The single-threaded CPU LBVH is the performance baseline. An exhaustive AABB check
provides the reference set of overlapping object pairs.

The [construction and traversal interface](docs/tree_contract.md) supports
both an uploaded CPU tree and a tree built directly on the GPU by the
[C1 baseline](docs/superpowers/specs/2026-12-28-c1-design.md).
C2 and the GPU traversal variants T1 and T2 remain separate milestones.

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

## C1 CUDA construction

On a CUDA machine with NVCC, CUB, Thrust and a compatible GPU, select the target
architecture for that machine. For example, on a V100 run

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DLBVH_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
```

Link `lbvh_c1` from CUDA C++17. The library is also available with
`-DBUILD_TESTING=OFF`. C1 reduces the scene bounds, sorts composite Morton
keys, expands one tree level at a time and merges bounds in reverse order.
The host reads the queue status after each expansion. The
[builder](include/lbvh/build_c1.cuh) synchronizes its stream before return.

```cpp
#include "lbvh/build_c1.cuh"
#include "lbvh/device_tree.cuh"

// boxes is a host vector in original ID order. Validate it before upload.
for (const auto& box : boxes)
    if (!lbvh::valid(box)) throw std::invalid_argument("invalid AABB");
thrust::device_vector<lbvh::Aabb> input = boxes;
lbvh::DeviceTree built(boxes.size());
lbvh::build_c1(thrust::raw_pointer_cast(input.data()), built.buffers(), nullptr);
lbvh::TreeView tree = built.view();
```

Keep `built` alive for all users of the view. T1 also needs the original
device input. C1 uses signed CUB item counts and rejects N above `INT_MAX`.

The [handoff test](tests/device_tree_test.cu) checks the device layout.
The [C1 test](tests/build_c1_test.cu) compares downloaded GPU trees with the
CPU builder, including all links, ranges, leaf IDs and bounds. It uses CPU
queries to check the tree independently of future GPU traversal code.

On the university cluster, submit `sbatch scripts/check_c1.sbatch` from the
project root. The job selects `edu_v100` by default. For the A40 fallback,
submit `sbatch --partition=edu_a40 scripts/check_c1.sbatch`. The job checks
the library with tests disabled, runs the full CUDA-enabled Release suite,
then runs four Compute Sanitizer tools on the smaller C1 cases. Logs, source
hashes and the exit code are saved under `results/c1/<job-id>/`.
