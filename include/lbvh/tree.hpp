#pragma once

#include "lbvh/types.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace lbvh {

LBVH_HD inline Index branch_count(Index n) { return n ? n - 1 : 0; }
LBVH_HD inline Index node_count(Index n) { return n + branch_count(n); }

// Pass by value. For a CUDA launch all three pointers must address device arrays.
struct TreeView {
    const Aabb* bounds;
    const Branch* branches;
    const Index* sorted_ids;
    Index count; // Number of objects, not number of nodes.

    LBVH_HD Index root() const { return count ? 0 : invalid_index; }
    LBVH_HD bool is_leaf(Index node) const { return node >= count - 1; }
    LBVH_HD Index leaf_node(Index rank) const { return count - 1 + rank; }
    LBVH_HD Index first_leaf(Index node) const {
        return is_leaf(node) ? node - (count - 1) : branches[node].first;
    }
    LBVH_HD Index last_leaf(Index node) const {
        return is_leaf(node) ? node - (count - 1) : branches[node].last;
    }
    LBVH_HD Index object_id(Index leaf) const { return sorted_ids[leaf - (count - 1)]; }
};

// Non-owning output of either construction variant. The same allocation
// becomes a read-only traversal input once all build writes have completed.
struct TreeBuffers {
    Aabb* bounds;
    Branch* branches;
    Index* sorted_ids;
    Index count;

    LBVH_HD TreeView view() const { return {bounds, branches, sorted_ids, count}; }
};

static_assert(std::is_trivially_copyable_v<TreeView> && std::is_trivially_copyable_v<TreeBuffers>);

// Host owner. The input array stays in original ID order.
struct Tree {
    std::vector<Aabb> bounds;      // Internal nodes, then Morton-ordered leaves.
    std::vector<Branch> branches;  // Internal nodes only.
    std::vector<Index> sorted_ids; // Leaf rank -> original object ID.

    static Tree allocate(std::size_t count) {
        if (count > max_objects) throw std::length_error("too many AABBs for 32-bit node indices");
        const auto n = static_cast<Index>(count);
        return {std::vector<Aabb>(node_count(n)), std::vector<Branch>(branch_count(n)),
                std::vector<Index>(n)};
    }

    Index checked_count() const {
        if (sorted_ids.size() > max_objects) throw std::invalid_argument("too many objects");
        const auto n = static_cast<Index>(sorted_ids.size());
        if (bounds.size() != node_count(n) || branches.size() != branch_count(n))
            throw std::invalid_argument("inconsistent LBVH array sizes");
        return n;
    }

    TreeBuffers buffers() & {
        return {bounds.data(), branches.data(), sorted_ids.data(), checked_count()};
    }

    TreeView view() const & {
        return {bounds.data(), branches.data(), sorted_ids.data(), checked_count()};
    }
    TreeView view() const && = delete;
};

} // namespace lbvh
