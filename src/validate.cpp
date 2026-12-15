#include "lbvh/validate.hpp"
#include "lbvh/morton.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace lbvh {
namespace {

// Each split creates two disjoint, strictly smaller intervals. Matching the
// expected interval also rules out cycles and shared nodes. With N leaves and
// N-1 branches this accounts for every node, regardless of branch numbering.
void check_node(TreeView tree, Index node, Index first, Index last, Index depth) {
    if (depth > max_tree_depth)
        throw std::invalid_argument("excessive tree depth at node " + std::to_string(node));
    if (tree.first_leaf(node) != first || tree.last_leaf(node) != last)
        throw std::invalid_argument("wrong leaf interval at node " + std::to_string(node));
    if (tree.is_leaf(node)) return;

    const Branch b = tree.branches[node];
    if (b.left >= node_count(tree.count) || b.right >= node_count(tree.count))
        throw std::invalid_argument("child index out of bounds at node " + std::to_string(node));
    const Index split = tree.last_leaf(b.left);
    if (split < first || split >= last)
        throw std::invalid_argument("invalid split at node " + std::to_string(node));
    check_node(tree, b.left, first, split, depth + 1);
    check_node(tree, b.right, split + 1, last, depth + 1);
    if (!(tree.bounds[node] == merge(tree.bounds[b.left], tree.bounds[b.right])))
        throw std::invalid_argument("incorrect union at node " + std::to_string(node));
}

std::string describe(Pair p) {
    return "(" + std::to_string(p.i) + ", " + std::to_string(p.j) + ")";
}

void check_list(std::size_t count, std::vector<Pair>& pairs, const std::string& name) {
    for (Pair p : pairs)
        if (p.i >= p.j || p.j >= count)
            throw std::invalid_argument(name + " invalid pair " + describe(p));
    std::sort(pairs.begin(), pairs.end());
    const auto duplicate = std::adjacent_find(pairs.begin(), pairs.end());
    if (duplicate != pairs.end())
        throw std::invalid_argument(name + " duplicate pair " + describe(*duplicate));
}

} // namespace

void validate_tree(const std::vector<Aabb>& boxes, const Tree& tree) {
    const TreeView view = tree.view();
    const Index n = view.count;
    if (boxes.size() != n) throw std::invalid_argument("tree and input box counts differ");
    if (n == 0) return;

    std::vector<bool> seen(n);
    for (Index rank = 0; rank < n; ++rank) {
        const Index id = view.sorted_ids[rank];
        if (id >= n || seen[id])
            throw std::invalid_argument("invalid or duplicate ID at rank " + std::to_string(rank));
        seen[id] = true;
        if (!valid(boxes[id]) || !(view.bounds[view.leaf_node(rank)] == boxes[id]))
            throw std::invalid_argument("invalid or mismatched AABB for ID " + std::to_string(id));
    }
    check_node(view, view.root(), 0, view.count - 1, 0);

    // The verified root is now safe to use as the normalization domain.
    std::uint64_t previous = 0;
    for (Index rank = 0; rank < n; ++rank) {
        const Index id = view.sorted_ids[rank];
        const auto key = morton_key(boxes[id], view.bounds[view.root()], id);
        if (rank != 0 && key <= previous)
            throw std::invalid_argument("incorrect Morton order at rank " + std::to_string(rank));
        previous = key;
    }
}

void validate_pairs(std::size_t object_count, std::vector<Pair> expected, std::vector<Pair> actual) {
    if (object_count > max_objects) throw std::invalid_argument("too many objects");
    check_list(object_count, expected, "reference");
    check_list(object_count, actual, "result");
    const auto [e, a] = std::mismatch(expected.begin(), expected.end(), actual.begin(), actual.end());
    if (e != expected.end() && (a == actual.end() || *e < *a))
        throw std::invalid_argument("missing pair " + describe(*e));
    if (a != actual.end())
        throw std::invalid_argument("extra pair " + describe(*a));
}

} // namespace lbvh
