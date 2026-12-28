# Development guidelines for the LBVH project

This repository implements GPU-accelerated broad-phase collision detection.
Read the [proposal](LBVH_Collision_Detection_Proposal.pdf), [README](README.md)
and [tree contract](docs/tree_contract.md) before changing an algorithm.
Use English for code, comments, documentation, diagnostics, reports, commits
and project communication. Keep this file current when requirements change.

## Scope and reviews

1. Check the current branch and working tree. Preserve unrelated work. For
   construction development use `dev-mumei` unless directed otherwise.
2. Ask the user about ambiguous requirements that affect correctness, scope,
   shared interfaces or evaluation. Document the algorithm, data ownership,
   thread mapping, memory access, synchronization and validation strategy.
   Wait for explicit design approval before implementing.
3. Implement only the approved scope. Test it and present the diff and
   correctness evidence. Obtain separate implementation approval before
   committing and pushing. Stage only reviewed files.
4. After the approved baseline is committed and pushed, collect performance
   data and analyze it before optimizing or refactoring. Keep the baseline
   runnable. Validate each optimization independently on identical inputs.
   Record the hypothesis, change, evidence and trade-offs.

## Engineering priorities

- Prioritize correctness, then measured performance, then simplicity and
  maintainability. Match the repository's C++17 and CUDA C++17 style.
- Keep the CPU-only CMake build working. Gate CUDA targets behind
  `LBVH_ENABLE_CUDA`. Keep tests selectable via `BUILD_TESTING`.
- Reuse the shared headers and established CUDA primitives. Prefer CUB for
  standard operations such as radix sort and reduction and existing Thrust
  containers for device ownership. Add dependencies only when justified.
- Favor direct functions and plain data structures. Avoid speculative
  abstractions, unnecessary wrappers and template metaprogramming.
- Comment core algorithms in English. Explain invariants, index arithmetic,
  synchronization and non-obvious decisions. Connect CUDA choices to relevant
  course concepts such as coalescing, divergence, reductions, atomics and streams.
- Check CUDA calls, kernel launches and asynchronous errors at synchronization
  boundaries. Specify buffer capacity, ownership, lifetime and stream ordering.

## Algorithm and interface invariants

- Preserve the single-threaded CPU LBVH as the performance baseline.
  Use CPU brute force as the correctness reference for complete pair sets.
- Keep Morton encoding, sorting, topology, AABB propagation and traversal
  distinct. Preserve independently selectable C1 (level by level), C2
  (parallel longest-common-prefix construction), T1 (input order) and T2
  (Morton order with subtree pruning) as each becomes available.
- Do not change approved algorithms, shared data structures, public APIs or
  overlap semantics without approval. Exact detection is required.
- Reuse [`morton_key`](include/lbvh/morton.hpp) and the original ID tie-breaker.
  Keep input order intact. Builders populate [`TreeBuffers`](include/lbvh/tree.hpp).
  Traversal reads `TreeView` and follows explicit child links. Keep construction
  scratch private. Never pass host pointers to a device kernel.
- Handle empty and singleton scenes, repeated Morton codes, degenerate boxes,
  zero-span axes and touching boundaries. Report each overlapping pair once
  using original IDs with `i < j`. Use 64-bit totals. Report stack, queue and
  output overflow explicitly. A truncated result cannot pass full validation.

## Tests and HPC

- Run the CPU tests with CTest. For CUDA changes, also run the CUDA-enabled
  suite on a real GPU. Include targeted edge cases and repeat builds.
  Use [`validate_tree` and `validate_pairs`](include/lbvh/validate.hpp).
  Check the required split rule separately because multiple trees can satisfy
  the structural contract. Compare full pair sets where exhaustive checking
  is practical. Report missing, extra, duplicate, self and invalid pairs.
- Use SSH for access and Slurm for compilation, GPU tests and benchmarks.
  Use a job-specific scratch directory and retain logs outside temporary storage.
  Keep credentials and unrelated workspace files out of uploads and commits.
- Prefer the HPC V100 (`edu_v100`, `sm_70`). Use the A40 (`edu_a40`, `sm_86`)
  only as a fallback. Defer desktop GTX 1060 testing to a later stage.
  Keep architectures configurable and preserve V100 compatibility. Check
  the installed toolkit and actual GPU in each allocation. Label each run
  with the hardware that produced its results.
- Record revision or source hashes, job ID, device, compiler, driver, flags,
  commands and exit status. Run sanitizer checks separately from benchmarks.
  Distinguish local checks, hardware validation and unverified assumptions.

## Measurement and reporting

- Use fixed seeds and identical inputs, overlap rules and output modes.
  Start with seed 42, uniform, clustered and high-overlap scenes at 1k, 10k
  and 100k boxes. Extend to 1M where feasible. Report pair counts.
- Follow the CPU benchmark convention of one warm-up and five measured runs
  by default. Report median build, query and full-pipeline times from separate
  samples of each interval. Distinguish device processing, host coordination,
  allocation and transfers. Exclude generation, file I/O and correctness checks.
- Report throughput, peak GPU memory in MiB, visits per query and pair errors
  where applicable. Compute CPU/GPU speedup on comparable work, including
  transfers for the full pipeline. Report C1/C2 and T1/T2 ratios only when
  both variants have been measured. Label count-only results explicitly.
- Keep raw observations and reproducible commands. Never invent results,
  imply GPU validation from CPU tests or present estimates as measurements.
