#pragma once

#include "lbvh/tree.hpp"

#include <thrust/copy.h>
#include <thrust/device_vector.h>

namespace lbvh {

// Owns device memory. Keep this object alive until all streams using its views finish.
class DeviceTree {
public:
    // Allocate the final output arrays before launching a construction variant.
    explicit DeviceTree(std::size_t count) {
        if (count > max_objects) throw std::length_error("too many AABBs for 32-bit node indices");
        const auto n = static_cast<Index>(count);
        bounds_.resize(node_count(n));
        branches_.resize(branch_count(n));
        sorted_ids_.resize(n);
    }

    // Upload a CPU reference tree so traversal can be developed independently.
    explicit DeviceTree(const Tree& tree) {
        tree.checked_count();
        bounds_ = tree.bounds;
        branches_ = tree.branches;
        sorted_ids_ = tree.sorted_ids;
    }

    TreeBuffers buffers() & {
        return {thrust::raw_pointer_cast(bounds_.data()), thrust::raw_pointer_cast(branches_.data()),
                thrust::raw_pointer_cast(sorted_ids_.data()), static_cast<Index>(sorted_ids_.size())};
    }

    TreeView view() const & {
        return {thrust::raw_pointer_cast(bounds_.data()), thrust::raw_pointer_cast(branches_.data()),
                thrust::raw_pointer_cast(sorted_ids_.data()), static_cast<Index>(sorted_ids_.size())};
    }
    TreeView view() const && = delete;

    Tree download() const {
        Tree tree = Tree::allocate(sorted_ids_.size());
        thrust::copy(bounds_.begin(), bounds_.end(), tree.bounds.begin());
        thrust::copy(branches_.begin(), branches_.end(), tree.branches.begin());
        thrust::copy(sorted_ids_.begin(), sorted_ids_.end(), tree.sorted_ids.begin());
        return tree;
    }

private:
    thrust::device_vector<Aabb> bounds_;
    thrust::device_vector<Branch> branches_;
    thrust::device_vector<Index> sorted_ids_;
};

} // namespace lbvh
