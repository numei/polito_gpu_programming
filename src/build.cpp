#include "lbvh/build.hpp"
#include "lbvh/morton.hpp"

#include <algorithm>
#include <stdexcept>

namespace lbvh {
namespace {

// The highest differing bit of the endpoint keys partitions the range.
// A key belongs to the left child iff it shares that bit with the first key,
// i.e. its XOR with the first key is smaller than its XOR with the last.
Index find_split(const std::vector<std::uint64_t>& keys, Index first, Index last) {
    Index lo = first, hi = last;
    while (hi - lo > 1) {
        const Index mid = lo + (hi - lo) / 2;
        if ((keys[mid] ^ keys[first]) < (keys[mid] ^ keys[last]))
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

// Each recursive step consumes at least one key bit. Internal numbering is
// private to the builder, so traversal follows the explicit child links.
Index build_range(TreeBuffers tree, const std::vector<std::uint64_t>& keys,
                  Index first, Index last, Index& next_branch) {
    if (first == last) return tree.view().leaf_node(first);

    const Index node = next_branch++;
    const Index split = find_split(keys, first, last);
    const Index left = build_range(tree, keys, first, split, next_branch);
    const Index right = build_range(tree, keys, split + 1, last, next_branch);
    tree.branches[node] = {left, right, first, last};
    tree.bounds[node] = merge(tree.bounds[left], tree.bounds[right]);
    return node;
}

} // namespace

Tree build_cpu(const std::vector<Aabb>& boxes) {
    if (boxes.empty()) return {};
    Tree tree = Tree::allocate(boxes.size());
    const TreeBuffers out = tree.buffers();
    const Index n = out.count;
    Aabb scene = boxes.front();
    for (const Aabb& box : boxes) {
        if (!valid(box)) throw std::invalid_argument("invalid AABB in input");
        scene = merge(scene, box);
    }

    std::vector<std::uint64_t> keys(n);
    for (Index id = 0; id < n; ++id) keys[id] = morton_key(boxes[id], scene, id);
    std::sort(keys.begin(), keys.end());

    for (Index rank = 0; rank < n; ++rank) {
        const Index id = static_cast<Index>(keys[rank]);
        out.sorted_ids[rank] = id;
        out.bounds[out.view().leaf_node(rank)] = boxes[id];
    }
    Index next_branch = 0;
    build_range(out, keys, 0, n - 1, next_branch);
    return tree;
}

} // namespace lbvh
