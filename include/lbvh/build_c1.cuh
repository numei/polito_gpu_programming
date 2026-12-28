#pragma once

#include "lbvh/tree.hpp"

#include <cuda_runtime_api.h>

namespace lbvh {

// Build into caller-owned device arrays on stream. The caller must validate
// all out.count boxes with valid() before upload. Input and output must be
// disjoint and remain alive through this call. On success the tree is ready
// for traversal. Discard its contents if the build throws.
void build_c1(const Aabb* d_boxes, TreeBuffers out, cudaStream_t stream);

} // namespace lbvh
