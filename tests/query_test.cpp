#include "check.hpp"
#include "lbvh/query.hpp"

#include <algorithm>
#include <stdexcept>

using namespace lbvh;

int main() {
    const Aabb a{{0, 0, 0}, {1, 1, 1}};
    const Aabb b{{1, 0, 0}, {2, 1, 1}};
    const Aabb c{{1.5f, 0, 0}, {2.5f, 1, 1}};
    const Aabb d{{3, 0, 0}, {4, 1, 1}};
    // a and b touch, b and c overlap, d is isolated. Ranks differ from IDs.
    const std::vector<Aabb> boxes{b, d, a, c};
    const Tree tree{{{{0, 0, 0}, {4, 1, 1}}, {{0, 0, 0}, {2, 1, 1}},
                     {{1.5f, 0, 0}, {4, 1, 1}}, a, b, c, d},
                    {{1, 2, 0, 3}, {3, 4, 0, 1}, {5, 6, 2, 3}},
                    {2, 0, 3, 1}};
    const std::vector<Pair> expected{{0, 2}, {0, 3}};
    CHECK(brute_force(boxes) == expected);
    auto input = query_cpu(boxes, tree.view(), QueryOrder::input);
    auto morton = query_cpu(boxes, tree.view());
    for (auto* result : {&input, &morton}) {
        std::sort(result->pairs.begin(), result->pairs.end());
        CHECK(result->pairs == expected);
        CHECK(result->pair_count == 2);
    }
    // Count each popped node. A rank-pruned branch is visited, its children aren't.
    CHECK(input.node_visits == 24);
    CHECK(morton.node_visits == 16);

    const auto capped = query_cpu(boxes, tree.view(), QueryOrder::input, 1);
    CHECK(capped.pair_count == 2 && capped.pairs.size() == 1);
    CHECK(std::find(expected.begin(), expected.end(), capped.pairs.front()) != expected.end());
    const auto counted = query_cpu(boxes, tree.view(), QueryOrder::morton, 0);
    CHECK(counted.pair_count == 2 && counted.pairs.empty());
    CHECK(counted.node_visits == morton.node_visits);

    const Tree empty;
    const Tree single{{a}, {}, {0}};
    CHECK(brute_force({}).empty());
    CHECK(query_cpu({}, empty.view()).node_visits == 0);
    CHECK(query_cpu({a}, single.view()).pair_count == 0);
    CHECK(query_cpu({a}, single.view(), QueryOrder::input).pairs.empty());
    try {
        brute_force({a, {{2, 0, 0}, {1, 1, 1}}});
        CHECK(false);
    } catch (const std::invalid_argument&) {
    }
    try {
        query_cpu({a}, tree.view());
        CHECK(false);
    } catch (const std::invalid_argument&) {
    }
}
