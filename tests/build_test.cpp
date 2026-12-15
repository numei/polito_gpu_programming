#include "check.hpp"
#include "lbvh/build.hpp"
#include "lbvh/morton.hpp"
#include "lbvh/validate.hpp"

#include <limits>
#include <stdexcept>

using namespace lbvh;

static Aabb point(float x, float y = 0, float z = 0) {
    return {{x, y, z}, {x, y, z}};
}

static void test_encoding() {
    const Aabb unit{{0, 0, 0}, {1, 1, 1}};
    CHECK(morton_code(point(0), unit) == 0);
    CHECK(morton_code(point(1, 1, 1), unit) == 0x3fffffffu);
    CHECK(morton_code(point(0.5f), unit) == (1u << 29));
    CHECK(morton_code(point(0, 0.5f), unit) == (1u << 28));
    CHECK(morton_code(point(0, 0, 0.5f), unit) == (1u << 27));
    CHECK(morton_code(point(0, 0, 1.0f / 1024), unit) == 1);
    CHECK(morton_code(point(-4, 5, 6), point(-4, 5, 6)) == 0);
    CHECK(morton_key(point(0, 0, 1.0f / 1024), unit, 19) == (1ull << 32) + 19);
    const float limit = std::numeric_limits<float>::max();
    const Aabb span{{-limit, 0, 0}, {limit, 0, 0}};
    CHECK(morton_code(span, span) == (1u << 29));
    CHECK(morton_code(point(limit), span) == 0x24924924u);
}

static void test_topology() {
    const auto empty = build_cpu({});
    validate_tree({}, empty);
    const auto one = build_cpu({point(-1)});
    validate_tree({point(-1)}, one);
    CHECK(one.view().is_leaf(one.view().root()));
    CHECK(one.view().object_id(0) == 0);

    // Non-median radix split. The first three keys share the high x bit.
    const std::vector<Aabb> boxes{point(8), point(2), point(-2), point(-1)};
    auto tree = build_cpu(boxes);
    validate_tree(boxes, tree);
    CHECK(tree.sorted_ids == std::vector<Index>{2, 3, 1, 0});
    CHECK(tree.bounds[0] == Aabb{{-2, 0, 0}, {8, 0, 0}});
    CHECK(tree.view().last_leaf(tree.branches[0].left) == 2);
    CHECK(tree.view().object_id(tree.branches[0].right) == 0);

    // All keys share the 30 spatial bits. Low ID bits still produce a radix tree.
    const std::vector<Aabb> tied(1025, point(2));
    const auto duplicates = build_cpu(tied);
    validate_tree(tied, duplicates);
    for (Index rank = 0; rank < tied.size(); ++rank)
        CHECK(duplicates.sorted_ids[rank] == rank);
    CHECK(duplicates.view().last_leaf(duplicates.branches[0].left) == 1023);

    for (const Aabb bad : {point(std::numeric_limits<float>::infinity()),
                           Aabb{{0, 1, 0}, {1, 0, 1}}}) {
        try {
            build_cpu({point(0), bad});
            CHECK(false);
        } catch (const std::invalid_argument&) {}
    }
}

int main() {
    test_encoding();
    test_topology();
}
