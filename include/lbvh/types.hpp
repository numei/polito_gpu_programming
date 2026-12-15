#pragma once

#include <cfloat>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__)
#define LBVH_HD __host__ __device__
#else
#define LBVH_HD
#endif

namespace lbvh {

using Index = std::uint32_t;
inline constexpr Index invalid_index = 0xffffffffu;
inline constexpr Index max_objects = 0x80000000u; // 2N-1 nodes, with a sentinel left over.
inline constexpr Index max_tree_depth = 62; // 30 Morton bits followed by 32 object ID bits.

struct Vec3 {
    float x, y, z;
};

struct Aabb {
    Vec3 min, max;
};

struct alignas(16) Branch {
    Index left, right; // Absolute node indices.
    Index first, last; // Inclusive ranks in sorted_ids.
};

struct alignas(8) Pair {
    Index i, j; // Original input IDs, i < j.
};

static_assert(sizeof(float) == 4 && sizeof(Aabb) == 24 && sizeof(Branch) == 16 && sizeof(Pair) == 8);
static_assert(std::is_trivially_copyable_v<Aabb> && std::is_trivially_copyable_v<Branch> &&
              std::is_trivially_copyable_v<Pair>);

LBVH_HD inline bool valid_interval(float lo, float hi) {
    return -FLT_MAX <= lo && lo <= hi && hi <= FLT_MAX;
}

LBVH_HD inline bool valid(Aabb a) {
    return valid_interval(a.min.x, a.max.x) && valid_interval(a.min.y, a.max.y) &&
           valid_interval(a.min.z, a.max.z);
}

// Closed intervals: face, edge and corner contact all count.
LBVH_HD inline bool overlaps(Aabb a, Aabb b) {
    return a.min.x <= b.max.x && b.min.x <= a.max.x &&
           a.min.y <= b.max.y && b.min.y <= a.max.y &&
           a.min.z <= b.max.z && b.min.z <= a.max.z;
}

LBVH_HD inline Aabb merge(Aabb a, Aabb b) {
    return {{a.min.x < b.min.x ? a.min.x : b.min.x,
             a.min.y < b.min.y ? a.min.y : b.min.y,
             a.min.z < b.min.z ? a.min.z : b.min.z},
            {a.max.x > b.max.x ? a.max.x : b.max.x,
             a.max.y > b.max.y ? a.max.y : b.max.y,
             a.max.z > b.max.z ? a.max.z : b.max.z}};
}

LBVH_HD inline bool operator==(Aabb a, Aabb b) {
    return a.min.x == b.min.x && a.min.y == b.min.y && a.min.z == b.min.z &&
           a.max.x == b.max.x && a.max.y == b.max.y && a.max.z == b.max.z;
}

LBVH_HD inline Pair canonical_pair(Index a, Index b) {
    return a < b ? Pair{a, b} : Pair{b, a};
}

LBVH_HD inline bool operator==(Pair a, Pair b) {
    return a.i == b.i && a.j == b.j;
}

LBVH_HD inline bool operator<(Pair a, Pair b) {
    return a.i < b.i || (a.i == b.i && a.j < b.j);
}

} // namespace lbvh
