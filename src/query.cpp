#include "lbvh/query.hpp"

#include <stdexcept>

namespace lbvh {

QueryResult query_cpu(const std::vector<Aabb>& boxes, TreeView tree,
                      QueryOrder order, std::size_t max_stored) {
    if (tree.count != boxes.size()) {
        throw std::invalid_argument("Tree and input box counts differ");
    }
    const bool morton = order == QueryOrder::morton;
    QueryResult result;
    Index stack[max_tree_depth + 1]; // One pending sibling per level plus the next node.
    for (Index q = 0; q < tree.count; ++q) {
        const Index id = morton ? tree.sorted_ids[q] : q;
        const Aabb box = morton ? tree.bounds[tree.leaf_node(q)] : boxes[q];
        Index size = 0;
        stack[size++] = tree.root();
        while (size) {
            const Index node = stack[--size];
            ++result.node_visits;
            // T2 assigns each pair to the earlier rank, irrespective of its ID.
            if (morton && tree.last_leaf(node) <= q) {
                continue;
            }
            if (!overlaps(box, tree.bounds[node])) {
                continue;
            }
            if (!tree.is_leaf(node)) {
                if (size >= max_tree_depth) {
                    throw std::overflow_error("LBVH traversal stack exhausted");
                }
                stack[size++] = tree.branches[node].right;
                stack[size++] = tree.branches[node].left;
                continue;
            }
            const Index other = tree.object_id(node);
            if (!morton && other <= id) {
                continue; // T1 assigns each pair to the smaller original ID.
            }
            ++result.pair_count;
            if (result.pairs.size() < max_stored) {
                result.pairs.push_back(canonical_pair(id, other));
            }
        }
    }
    return result;
}

std::vector<Pair> brute_force(const std::vector<Aabb>& boxes) {
    if (boxes.size() > max_objects) {
        throw std::length_error("Too many boxes for LBVH indices");
    }
    for (const Aabb& box : boxes) {
        if (!valid(box)) throw std::invalid_argument("invalid AABB in input");
    }
    std::vector<Pair> pairs;
    for (Index i = 0; i < boxes.size(); ++i) {
        for (Index j = i + 1; j < boxes.size(); ++j) {
            if (overlaps(boxes[i], boxes[j])) {
                pairs.push_back({i, j});
            }
        }
    }
    return pairs;
}

} // namespace lbvh
