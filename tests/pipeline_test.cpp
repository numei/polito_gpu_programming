#include "check.hpp"
#include "lbvh/build.hpp"
#include "lbvh/dataset.hpp"
#include "lbvh/query.hpp"
#include "lbvh/validate.hpp"

#include <algorithm>
#include <utility>

using namespace lbvh;

// Simulate independent construction and traversal modules sharing only flat buffers.
static void hand_off(TreeBuffers out, const Tree& built) {
    std::copy(built.bounds.begin(), built.bounds.end(), out.bounds);
    std::copy(built.branches.begin(), built.branches.end(), out.branches);
    std::copy(built.sorted_ids.begin(), built.sorted_ids.end(), out.sorted_ids);
}

static void check_scene(const std::vector<Aabb>& boxes) {
    auto tree = Tree::allocate(boxes.size());
    hand_off(tree.buffers(), build_cpu(boxes));
    validate_tree(boxes, tree);
    const auto expected = brute_force(boxes);
    for (auto order : {QueryOrder::input, QueryOrder::morton}) {
        auto actual = query_cpu(boxes, tree.buffers().view(), order);
        CHECK(actual.pair_count == expected.size());
        validate_pairs(boxes.size(), expected, std::move(actual.pairs));
    }
}

int main() {
    check_scene({});
    check_scene(std::vector<Aabb>(129, Aabb{{-1, 0, 0}, {1, 0, 0}}));
    check_scene({{{3, 0, 0}, {5, 0, 0}}, {{0, 0, 0}, {3, 0, 0}},
                 {{1, 0, 0}, {2, 0, 0}}, {{1, 0, 0}, {2, 0, 0}}});
    for (auto scene : {Distribution::uniform, Distribution::clustered, Distribution::high_overlap})
        for (Index n : {1u, 2u, 3u, 31u, 256u, 1000u})
            for (Index seed : {0u, 42u})
                check_scene(generate_scene(scene, n, seed));
    try {
        Tree::allocate(std::size_t{max_objects} + 1);
        CHECK(false);
    } catch (const std::length_error&) {}
}
