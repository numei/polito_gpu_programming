#pragma once

#include "lbvh/tree.hpp"

#include <cstddef>
#include <limits>

namespace lbvh {

enum class QueryOrder { input, morton };

struct QueryResult {
    std::vector<Pair> pairs;
    std::uint64_t pair_count = 0;  // Includes matches beyond max_stored.
    std::uint64_t node_visits = 0; // Every stack pop, including pruned nodes.
};

// Requires a valid host tree built from boxes. Use max_stored = 0 to count only.
QueryResult query_cpu(const std::vector<Aabb>& boxes, TreeView tree,
                      QueryOrder order = QueryOrder::morton,
                      std::size_t max_stored = std::numeric_limits<std::size_t>::max());

// Exhaustive reference for small scenes. Pairs are in lexicographic ID order.
std::vector<Pair> brute_force(const std::vector<Aabb>& boxes);

} // namespace lbvh
