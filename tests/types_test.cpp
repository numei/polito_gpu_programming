#include "check.hpp"
#include "lbvh/tree.hpp"

#include <limits>
#include <utility>

using namespace lbvh;

template<class T, class = void> constexpr bool can_view = false;
template<class T> constexpr bool can_view<T, std::void_t<decltype(std::declval<T>().view())>> = true;
static_assert(can_view<const Tree&> && !can_view<Tree&&>, "a temporary tree cannot own a view");

int main() {
    const Aabb unit{{0, 0, 0}, {1, 1, 1}};
    const Aabb point{{1, 1, 1}, {1, 1, 1}};
    CHECK(valid(point));
    CHECK(overlaps(unit, point));
    CHECK(overlaps(point, unit));
    CHECK(overlaps(unit, {{1, 0, 0}, {2, 1, 1}}));
    CHECK(!overlaps(unit, {{0, 1.01f, 0}, {1, 2, 1}}));
    CHECK(!overlaps(unit, {{0, 0, -2}, {1, 1, -1}}));
    CHECK(!overlaps(unit, {{2, 0, 0}, {3, 1, 1}}));
    CHECK(!valid({{0, 0, 3}, {1, 1, 2}}));
    CHECK(!valid({{0, 0, 0}, {1, std::numeric_limits<float>::infinity(), 1}}));
    CHECK(!valid({{std::numeric_limits<float>::quiet_NaN(), 0, 0}, {1, 1, 1}}));
    CHECK(merge(unit, {{-1, 1, 0}, {0, 2, 3}}) == Aabb{{-1, 0, 0}, {1, 2, 3}});
    CHECK(canonical_pair(17, 3) == Pair{3, 17});
    CHECK(Pair{1, 3} < Pair{1, 4});
    CHECK(Pair{1, 3} < Pair{2, 3});

    const Tree empty;
    CHECK(empty.view().root() == invalid_index);
    Tree tree{{unit, unit, point}, {{1, 2, 0, 1}}, {1, 0}};
    const auto view = tree.view();
    CHECK(view.count == 2);
    CHECK(view.root() == 0 && !view.is_leaf(0));
    CHECK(view.first_leaf(0) == 0 && view.last_leaf(0) == 1);
    CHECK(view.is_leaf(1) && view.is_leaf(2));
    CHECK(view.first_leaf(1) == 0 && view.last_leaf(1) == 0);
    CHECK(view.first_leaf(2) == 1 && view.last_leaf(2) == 1);
    CHECK(view.leaf_node(1) == 2);
    CHECK(view.object_id(1) == 1 && view.object_id(2) == 0);
    CHECK(view.bounds[view.branches[0].right] == point);
}
