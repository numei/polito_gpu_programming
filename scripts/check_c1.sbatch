#!/bin/bash -l
#SBATCH --job-name=lbvh-c1-check
#SBATCH --partition=edu_v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out

# Submit from the project root. Retain the evidence outside job-local scratch.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
result="$SLURM_SUBMIT_DIR/results/c1/$SLURM_JOB_ID"
mkdir -p "$result"
trap 'echo "$?" > "$result/exit_code.txt"' EXIT
exec > "$result/checks.log" 2>&1

case "$SLURM_JOB_PARTITION" in
    edu_v100) arch=70 ;;
    edu_a40)  arch=86 ;;
    *) echo "Unsupported partition $SLURM_JOB_PARTITION"; exit 1 ;;
esac
module purge
module load gcc/12.4.0 nvhpc-hpcx-cuda12/25.1 cmake/3.26
# The NVHPC module selects nvc++ by default. Use the same GCC host
# toolchain for both CPU sources and NVCC compilations.
export CXX="$(command -v g++)"
export CUDAHOSTCXX="$CXX"
export CUDACXX="$(command -v nvcc)"
set -x
{
    date -u
    hostname
    echo "$SLURM_JOB_ID $SLURM_JOB_PARTITION sm_$arch"
    module list
    cmake --version
    g++ --version
    nvcc --version
    nvidia-smi --query-gpu=name,driver_version --format=csv
    compute-sanitizer --version
} > "$result/environment.txt" 2>&1

work="${SCRATCH_FLASH:?Scratch storage required}/lbvh-c1-$SLURM_JOB_ID"
mkdir "$work"
cp -R CMakeLists.txt apps include src tests "$work/"
cp scripts/check_c1.sbatch "$work/"
cd "$work"
sha256sum CMakeLists.txt apps/*.cpp include/lbvh/* src/* tests/* check_c1.sbatch > "$result/sources.sha256"

# Check the standalone library first, then reuse the build for the test suite.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$arch" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DLBVH_ENABLE_CUDA=ON -DBUILD_TESTING=OFF
cmake --build build --parallel "$SLURM_CPUS_PER_TASK" --target lbvh_c1
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --parallel "$SLURM_CPUS_PER_TASK"
cp build/compile_commands.json "$result/"
ctest --test-dir build --output-on-failure --verbose

for tool in memcheck initcheck racecheck synccheck; do
    options=()
    if [[ "$tool" == memcheck ]]; then options+=(--leak-check full); fi
    compute-sanitizer --tool "$tool" "${options[@]}" --error-exitcode 99 \
        ./build/build_c1_test --small > "$result/$tool.log" 2>&1
done
