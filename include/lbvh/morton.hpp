#pragma once

#include "lbvh/types.hpp"

namespace lbvh {
namespace detail {

// Use double for the intermediate sums and span, even for extreme float inputs.
// The scene must enclose the box. A collapsed axis contributes no bits.
LBVH_HD inline Index quantize(float lo, float hi, float scene_lo, float scene_hi) {
    if (scene_lo == scene_hi) return 0;
    const double center = (static_cast<double>(lo) + hi) * 0.5;
    const double span = static_cast<double>(scene_hi) - scene_lo;
    const double cell = (center - scene_lo) * 1024.0 / span;
    return cell >= 1024.0 ? 1023u : static_cast<Index>(cell);
}

// Insert two zero bits between adjacent bits of a 10-bit coordinate.
LBVH_HD inline Index spread(Index x) {
    x = (x | (x << 16)) & 0x030000ffu;
    x = (x | (x <<  8)) & 0x0300f00fu;
    x = (x | (x <<  4)) & 0x030c30c3u;
    return (x | (x << 2)) & 0x09249249u;
}

} // namespace detail

LBVH_HD inline Index morton_code(Aabb box, Aabb scene) {
    const Index x = detail::quantize(box.min.x, box.max.x, scene.min.x, scene.max.x);
    const Index y = detail::quantize(box.min.y, box.max.y, scene.min.y, scene.max.y);
    const Index z = detail::quantize(box.min.z, box.max.z, scene.min.z, scene.max.z);
    return (detail::spread(x) << 2) | (detail::spread(y) << 1) | detail::spread(z);
}

// The ID breaks ties even when all centers quantize to the same cell.
LBVH_HD inline std::uint64_t morton_key(Aabb box, Aabb scene, Index id) {
    return (std::uint64_t{morton_code(box, scene)} << 32) | id;
}

} // namespace lbvh
