#pragma once

#include "lbvh/tree.hpp"

namespace lbvh {

// Single-threaded CPU baseline. The caller retains the original input order.
Tree build_cpu(const std::vector<Aabb>& boxes);

} // namespace lbvh
