#pragma once

#include "lbvh/types.hpp"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <vector>

namespace lbvh {

enum class Distribution { uniform, clustered, high_overlap };

// Boxes in [0,1]^3. The input row index is the object ID, before any Morton sort.
std::vector<Aabb> generate_scene(Distribution distribution, std::size_t count, std::uint32_t seed);

// Header: id,min_x,min_y,min_z,max_x,max_y,max_z. IDs must be contiguous from zero.
void write_scene(std::ostream& out, const std::vector<Aabb>& boxes);
std::vector<Aabb> read_scene(std::istream& in);

} // namespace lbvh
