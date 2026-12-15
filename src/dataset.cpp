#include "lbvh/dataset.hpp"

#include <algorithm>
#include <charconv>
#include <iomanip>
#include <istream>
#include <limits>
#include <locale>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace lbvh {
namespace {

constexpr char header[] = "id,min_x,min_y,min_z,max_x,max_y,max_z";

void check_size(std::size_t count) {
    if (count > max_objects)
        throw std::length_error("Scene exceeds the tree index range");
}

bool parse_box(const std::string& line, std::size_t expected_id, Aabb& box) {
    const char* end = line.data() + line.size();
    Index id;
    auto field = std::from_chars(line.data(), end, id);
    if (field.ec != std::errc{} || id != expected_id)
        return false;
    for (float* value : {&box.min.x, &box.min.y, &box.min.z, &box.max.x, &box.max.y, &box.max.z}) {
        if (field.ptr == end || *field.ptr != ',')
            return false;
        field = std::from_chars(field.ptr + 1, end, *value);
        if (field.ec != std::errc{})
            return false;
    }
    return field.ptr == end && valid(box);
}

} // namespace

std::vector<Aabb> generate_scene(Distribution distribution, std::size_t count, std::uint32_t seed) {
    check_size(count);
    // Scale side lengths by 1/ceil(cbrt(N)) to keep expected overlaps per query bounded.
    std::uint64_t cells = 1;
    while (cells * cells * cells < count)
        ++cells;

    // Integer draws on a 24-bit grid yield identical float32 coordinates across libraries.
    constexpr int grid = 1 << 24;
    const std::uint64_t base = (distribution == Distribution::high_overlap ? grid / 2 : grid / 8) / cells;
    std::mt19937 rng(seed);
    auto sample_axis = [&](float& lo, float& hi) {
        int center = static_cast<int>(rng() >> 8);
        if (distribution == Distribution::clustered) {
            // Compress each octant towards its center, creating eight clusters.
            center = center / 2 + (center < grid / 2 ? grid / 8 : 3 * grid / 8);
        }
        // Map a 32-bit draw into [base, 3 * base).
        const int radius = static_cast<int>(base + ((rng() * (2 * base)) >> 32));
        lo = static_cast<float>(std::max(0, center - radius)) / grid;
        hi = static_cast<float>(std::min(grid, center + radius)) / grid;
    };

    std::vector<Aabb> boxes(count);
    for (auto& box : boxes) {
        sample_axis(box.min.x, box.max.x);
        sample_axis(box.min.y, box.max.y);
        sample_axis(box.min.z, box.max.z);
    }
    return boxes;
}

void write_scene(std::ostream& out, const std::vector<Aabb>& boxes) {
    check_size(boxes.size());
    for (const auto& box : boxes)
        if (!valid(box))
            throw std::invalid_argument("Invalid AABB in scene");

    // Keep locale and numeric formatting independent of the caller's stream settings.
    std::ostringstream row;
    row.imbue(std::locale::classic());
    row << std::setprecision(std::numeric_limits<float>::max_digits10);
    out.write(header, sizeof(header) - 1).put('\n');
    for (std::size_t id = 0; id < boxes.size(); ++id) {
        const auto& box = boxes[id];
        row.str("");
        row << id << ',' << box.min.x << ',' << box.min.y << ',' << box.min.z
            << ',' << box.max.x << ',' << box.max.y << ',' << box.max.z << '\n';
        const auto text = row.str();
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
    }
    if (!out)
        throw std::runtime_error("Cannot write scene");
}

std::vector<Aabb> read_scene(std::istream& in) {
    std::string line;
    auto next_line = [&] {
        if (!std::getline(in, line))
            return false;
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        return true;
    };
    if (!next_line() || line != header)
        throw std::invalid_argument("Missing or invalid scene CSV header");

    std::vector<Aabb> boxes;
    while (next_line()) {
        check_size(boxes.size() + 1);
        Aabb b{};
        if (!parse_box(line, boxes.size(), b)) {
            throw std::invalid_argument("Invalid scene CSV row " + std::to_string(boxes.size() + 2));
        }
        boxes.push_back(b);
    }
    if (!in.eof() || in.bad())
        throw std::runtime_error("Failed to read scene");
    return boxes;
}

} // namespace lbvh
