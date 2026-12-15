# LBVH construction and traversal interface

The builder writes to [`TreeBuffers`](../include/lbvh/tree.hpp). Traversal receives
a read-only `TreeView` by value. Both refer to the same arrays, so creating the
view copies no tree data. The builder manages temporary Morton keys, parent
indices, merge counters and sorting workspace. Traversal needs none of these.

## Object IDs, leaf ranks and node indices

| Identifier | Range | Meaning |
| --- | --- | --- |
| Original object ID | `0 .. N-1` | Index into the input array `boxes[id]` and the ID used in output pairs |
| Leaf rank | `0 .. N-1` | Position in Morton order. `sorted_ids[rank]` gives the original ID |
| Node index | `0 .. 2N-2` | Index into `bounds[node]`, also used for child links |

For example, with N = 4 and `sorted_ids = [2, 0, 3, 1]`, the leaf at rank 0
is node 3 and represents object 2. If it overlaps the leaf at rank 1, the
output pair is `(0, 2)`.

## Construction output

For N ≥ 1, the builder fills three contiguous arrays using the
[shared types](../include/lbvh/types.hpp).

| Array | Length | Contents |
| --- | ---: | --- |
| `Aabb* bounds` | 2N−1 | 24 bytes per box. Six float32 coordinates in the order `min.x, min.y, min.z, max.x, max.y, max.z` |
| `Branch* branches` | N−1 | 16 bytes per branch. Four uint32 fields in the order `left, right, first, last` |
| `Index* sorted_ids` | N | 4 bytes per entry. A permutation of the original object IDs |

- `count` is always N. An empty tree has no nodes and `root()` returns
  `invalid_index`. When N = 1, node 0 is both the root and the only leaf.
- Every nonempty tree has root 0. Internal nodes occupy `[0, N-2]`.
  Leaf rank `rank` maps to node `N-1+rank`. Leaves have no `Branch` entry.
- Each leaf satisfies `bounds[leaf_node(rank)] == boxes[sorted_ids[rank]]`.
  Each internal box is the tight bounding box of its two children.
- `first` and `last` are inclusive leaf ranks. The root spans `[0, N-1]`.
  The left and right children span `[first, split]` and `[split+1, last]`.
  C1 and C2 may number internal nodes differently, so traversal must follow
  the explicit `left` and `right` links.
- [`morton_key`](../include/lbvh/morton.hpp) normalizes box centers against
  the bounding box of the entire scene. Each axis contributes 10 bits.
  An axis with zero extent contributes zeros. Each three-bit group contains
  x, y and z from most to least significant. Sort and split on the full key
  `(uint64_t(code) << 32) | id` so ties follow ascending original ID order.
- Node indices use uint32, allowing up to 2³¹ objects. Each split consumes at
  least one distinguishing key bit, so the maximum depth is 62 edges. A traversal
  that pops one node and pushes both children needs at most `max_tree_depth + 1`
  stack entries.

## Developing the two stages independently

Start by running the [CPU builder](../src/build.cpp) and
[CPU traversal](../src/query.cpp) on the same input.

```cpp
#include "lbvh/build.hpp"
#include "lbvh/dataset.hpp"
#include "lbvh/query.hpp"
#include "lbvh/validate.hpp"

void check_cpu() {
    using namespace lbvh;
    const auto boxes = generate_scene(Distribution::clustered, 1000, 42);
    const Tree tree = build_cpu(boxes);
    validate_tree(boxes, tree);
    const auto result = query_cpu(boxes, tree.view(), QueryOrder::morton);
    validate_pairs(boxes.size(), brute_force(boxes), result.pairs);
}
```

For CUDA, also include `lbvh/device_tree.cuh`. Both paths below provide a
`TreeView` to traversal.

```cpp
// Traversal development with a CPU-built tree.
lbvh::DeviceTree reference(lbvh::build_cpu(boxes));
lbvh::TreeView queries = reference.view();

// Construction development with writable device arrays.
lbvh::DeviceTree built(boxes.size());
lbvh::TreeBuffers output = built.buffers();
// Launch C1 or C2 with output, then order traversal after the build.
lbvh::TreeView ready = built.view();
```

`Tree` owns host memory and `DeviceTree` owns device memory. Views borrow these
arrays. Never pass the pointers in a host tree view directly to a CUDA kernel.
Keep the arrays and their owners alive until all operations using them finish.

Launch construction before traversal on the same stream. If the stages use
different streams, record an event after construction and have the traversal
stream wait for it. Once construction has finished and the stream is synchronized,
use `lbvh::validate_tree(boxes, built.download())` to check the builder independently.

## Traversal and pair output

Each thread first checks `q < tree.count`. The [`overlaps`](../include/lbvh/types.hpp)
predicate uses closed intervals. Face, edge and corner contact count as overlap.
The same rule applies to zero-volume boxes.

- **T1** queries by original ID. Pass the device array `d_boxes` in input order
  and query `d_boxes[q]`. For each overlapping leaf, emit a pair only when
  `tree.object_id(node) > q`.
- **T2** queries by Morton rank. The query box is `tree.bounds[tree.leaf_node(q)]`
  and its original ID is `tree.sorted_ids[q]`. Skip the entire subtree when
  `tree.last_leaf(node) <= q`. At an overlapping leaf, use `canonical_pair` to
  order the two original IDs. Applying the T1 ID filter here would miss pairs.

Each `Pair{i,j}` occupies 8 bytes and must satisfy `i < j`. Threads may emit
pairs in any order. Use a 64-bit counter for the total.

The fourth argument to `query_cpu` limits the number of stored pairs. Pass 0
to count only. If `pair_count > pairs.size()`, the stored output is incomplete.
Check GPU output capacity as well. On overflow, report the actual total and
rerun with sufficient space before validating the full pair set.

[`validate_pairs`](../src/validate.cpp) accepts pairs in any sequence. It rejects
out-of-range IDs, self-pairs, reversed IDs, duplicates, missing pairs and extra
pairs. For small scenes, compare directly against `brute_force(boxes)`.
