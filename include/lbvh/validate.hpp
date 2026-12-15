#pragma once

#include "lbvh/tree.hpp"

#include <cstddef>
#include <vector>

namespace lbvh {

// Host-side checks throw std::invalid_argument on the first discrepancy.
// Check the traversal contract independently of the builder's split strategy.
void validate_tree(const std::vector<Aabb>& boxes, const Tree& tree);

// Order is immaterial. Each list must contain unique pairs of original IDs i < j.
void validate_pairs(std::size_t object_count, std::vector<Pair> expected, std::vector<Pair> actual);

} // namespace lbvh
