#include "check.hpp"
#include "lbvh/dataset.hpp"

#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace lbvh;

static std::size_t count_overlaps(const std::vector<Aabb>& boxes) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < boxes.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            count += overlaps(boxes[i], boxes[j]);
    return count;
}

static void test_generation() {
    CHECK(generate_scene(Distribution::uniform, 0, 7).empty());
    const auto uniform = generate_scene(Distribution::uniform, 1000, 5489);
    const auto clustered = generate_scene(Distribution::clustered, 1000, 5489);
    const auto dense = generate_scene(Distribution::high_overlap, 1000, 5489);
    for (const auto* scene : {&uniform, &clustered, &dense}) {
        CHECK(scene->size() == 1000);
        for (const auto& box : *scene) {
            CHECK(valid(box));
            CHECK(box.min.x >= 0 && box.min.y >= 0 && box.min.z >= 0);
            CHECK(box.max.x <= 1 && box.max.y <= 1 && box.max.z <= 1);
        }
    }

    // Same benchmark inputs on different machines, including the first six MT19937 draws.
    constexpr float grid = 16777216.0f;
    CHECK(uniform.front() == Aabb{{13402257 / grid, 14636724 / grid, 1514398 / grid},
                                  {13935333 / grid, 15756608 / grid, 2746572 / grid}});
    CHECK(uniform == generate_scene(Distribution::uniform, 1000, 5489));
    CHECK(uniform != generate_scene(Distribution::uniform, 1000, 5490));
    const auto sparse_count = count_overlaps(uniform);
    const auto clustered_count = count_overlaps(clustered);
    const auto dense_count = count_overlaps(dense);
    CHECK(0 < sparse_count && sparse_count < clustered_count);
    CHECK(clustered_count < dense_count && dense_count < 100000);
    try {
        generate_scene(Distribution::uniform, std::size_t{max_objects} + 1, 0);
        CHECK(false);
    } catch (const std::length_error&) {
    }
}

static void test_csv() {
    const std::string header = "id,min_x,min_y,min_z,max_x,max_y,max_z\r\n";
    std::istringstream input(header + "0,-1,2,3,4,5,6\r\n1,0,0,0,0,0,0");
    CHECK(read_scene(input) == std::vector<Aabb>{{{-1, 2, 3}, {4, 5, 6}},
                                                {{0, 0, 0}, {0, 0, 0}}});

    auto boxes = generate_scene(Distribution::clustered, 511, 1);
    boxes.push_back({{-1.25f, 0, 0}, {std::numeric_limits<float>::denorm_min(),
                                      1, std::numeric_limits<float>::max()}});
    std::stringstream csv;
    struct DecimalComma : std::numpunct<char> {
        char do_decimal_point() const override { return ','; }
    };
    csv.imbue(std::locale(std::locale::classic(), new DecimalComma));
    csv << std::fixed;
    write_scene(csv, boxes);
    CHECK(csv.getloc() == csv.rdbuf()->getloc());
    CHECK(read_scene(csv) == boxes);
    std::stringstream empty;
    write_scene(empty, {});
    CHECK(read_scene(empty).empty());

    for (const auto& data : std::vector<std::string>{
             "", "wrong header\n", header + "1,0,0,0,1,1,1", header + "0,0,0,0,1,1",
             header + "0,0,0,0,1,1,1,", header + "0,0;0,0,1,1,1", header + "0,0,0,0,1,1,nan",
             header + "0,2,0,0,1,1,1", header + "0,0,0,0,1,1,1\n0,0,0,0,1,1,1"}) {
        std::istringstream malformed(data);
        try {
            read_scene(malformed);
            CHECK(false);
        } catch (const std::invalid_argument&) {
        }
    }
    std::ostringstream invalid;
    try {
        write_scene(invalid, {{{1, 0, 0}, {0, 0, 0}}});
        CHECK(false);
    } catch (const std::invalid_argument&) {
    }
    CHECK(invalid.str().empty());
}

int main() {
    test_generation();
    test_csv();
}
