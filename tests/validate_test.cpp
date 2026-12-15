#include "lbvh/validate.hpp"
#include "check.hpp"

#include <numeric>
#include <stdexcept>
#include <utility>

using namespace lbvh;

template <class F>
bool rejects(F check) {
    try {
        check();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void check_pairs() {
    const std::vector<Pair> expected{{0, 1}, {1, 2}};
    validate_pairs(0, {}, {});
    validate_pairs(3, expected, {{1, 2}, {0, 1}});
    CHECK(rejects([&] { validate_pairs(3, expected, {{0, 1}}); }));
    CHECK(rejects([&] { validate_pairs(3, expected, {{0, 1}, {0, 2}}); }));
    CHECK(rejects([&] { validate_pairs(3, expected, {{0, 1}, {1, 2}, {0, 2}}); }));
    CHECK(rejects([&] { validate_pairs(3, expected, {{0, 1}, {1, 2}, {0, 1}}); }));
    // Both sides being identical must not hide an invalid reference or result.
    for (const std::vector<Pair>& bad : std::vector<std::vector<Pair>>{
             {{1, 1}}, {{1, 0}}, {{0, 3}}, {{0, 1}, {1, 2}, {0, 1}}}) {
        CHECK(rejects([&] { validate_pairs(3, bad, bad); }));
    }
}

void check_tree() {
    const std::vector<Aabb> boxes{
        {{7, 0, 0}, {8, 1, 1}}, {{1, 0, 0}, {2, 1, 1}}, {{3, 0, 0}, {4, 1, 1}}};
    Tree tree;
    tree.bounds = {{{1, 0, 0}, {8, 1, 1}}, {{1, 0, 0}, {4, 1, 1}}, boxes[1], boxes[2], boxes[0]};
    tree.branches = {{1, 4, 0, 2}, {2, 3, 0, 1}};
    tree.sorted_ids = {1, 2, 0};
    validate_tree({}, {});
    validate_tree(boxes, tree);
    auto invalid_tree = [&](auto mutate) {
        Tree bad = tree;
        mutate(bad);
        return rejects([&] { validate_tree(boxes, bad); });
    };
    CHECK(invalid_tree([](Tree& t) { t.bounds.pop_back(); }));
    CHECK(invalid_tree([](Tree& t) { t.branches.clear(); }));
    CHECK(invalid_tree([](Tree& t) { t.sorted_ids.push_back(3); }));
    CHECK(invalid_tree([](Tree& t) { t.sorted_ids[1] = 3; }));
    CHECK(invalid_tree([](Tree& t) { t.bounds[2] = t.bounds[3]; }));
    CHECK(invalid_tree([](Tree& t) { t.bounds[1].max.x = 5; }));
    CHECK(invalid_tree([](Tree& t) { t.branches[0].last = 1; }));
    CHECK(invalid_tree([](Tree& t) { t.branches[0].left = 5; }));
    CHECK(invalid_tree([](Tree& t) { t.branches[0].right = 3; }));
    CHECK(invalid_tree([](Tree& t) { t.branches[1].right = 0; }));
    CHECK(invalid_tree([](Tree& t) {
        std::swap(t.sorted_ids[0], t.sorted_ids[1]);
        std::swap(t.bounds[2], t.bounds[3]);
    }));

    const Aabb inverted{{1, 0, 0}, {0, 1, 1}};
    Tree singleton;
    singleton.sorted_ids = {0};
    singleton.bounds = {inverted};
    CHECK(rejects([&] { validate_tree({inverted}, singleton); }));
}

// Equal bounds isolate indexing and the traversal depth limit from geometry.
Tree ladder(Index n) {
    Tree tree;
    tree.bounds.resize(2 * n - 1);
    tree.sorted_ids.resize(n);
    std::iota(tree.sorted_ids.begin(), tree.sorted_ids.end(), 0u);
    for (Index i = 0; i < n - 1; ++i) {
        const auto right = i + 2 == n ? 2 * n - 2 : i + 1;
        tree.branches.push_back({n - 1 + i, right, i, n - 1});
    }
    return tree;
}

int main() {
    check_pairs();
    check_tree();
    const Index n = max_tree_depth + 1;
    std::vector<Aabb> boxes(n);
    Tree tree = ladder(n);
    validate_tree(boxes, tree);
    std::swap(tree.sorted_ids[0], tree.sorted_ids[1]);
    CHECK(rejects([&] { validate_tree(boxes, tree); }));
    // Two equal IDs would also compare equal under the Morton tie-break.
    tree.sorted_ids[0] = 0;
    CHECK(rejects([&] { validate_tree(boxes, tree); }));
    boxes.push_back({});
    CHECK(rejects([&] { validate_tree(boxes, ladder(n + 1)); }));
}
