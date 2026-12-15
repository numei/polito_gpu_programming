#include "check.hpp"
#include "lbvh/build.hpp"
#include "lbvh/dataset.hpp"
#include "lbvh/device_tree.cuh"
#include "lbvh/morton.hpp"
#include "lbvh/validate.hpp"

#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

using namespace lbvh;

// Consume an uploaded CPU tree and populate a separate builder allocation.
// This exercises the handoff on the device without depending on C1/C2 or T1/T2.
struct CopyNode {
    TreeView src;
    TreeBuffers dst;

    LBVH_HD void operator()(Index node) const {
        dst.bounds[node] = src.bounds[node];
        if (src.is_leaf(node)) {
            const Index rank = src.first_leaf(node);
            const Aabb scene = src.bounds[src.root()];
            const auto key = morton_key(src.bounds[node], scene, src.object_id(node));
            const bool ordered = !rank || key > morton_key(src.bounds[node - 1], scene, src.object_id(node - 1));
            dst.sorted_ids[rank] = ordered ? src.object_id(node) : invalid_index;
        } else {
            const Branch b = src.branches[node];
            dst.branches[node] = {b.left, b.right, src.first_leaf(node), src.last_leaf(node)};
        }
    }
};

int main() {
    for (const Index n : {0u, 1u, 1000u}) {
        const auto boxes = generate_scene(Distribution::clustered, n, 42);
        const auto host = build_cpu(boxes);
        const DeviceTree uploaded(host);
        DeviceTree built(n);
        auto start = thrust::make_counting_iterator(Index{0});
        thrust::for_each_n(thrust::device, start, node_count(n), CopyNode{uploaded.view(), built.buffers()});
        validate_tree(boxes, built.download());
        CHECK(built.view().count == n);
    }
    try {
        DeviceTree oversized(std::size_t{max_objects} + 1);
        CHECK(false);
    } catch (const std::length_error&) {}
    try {
        DeviceTree malformed(Tree{{}, {}, {0}});
        CHECK(false);
    } catch (const std::invalid_argument&) {}
}
