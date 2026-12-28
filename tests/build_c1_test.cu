#include "check.hpp"
#include "lbvh/build.hpp"
#include "lbvh/build_c1.cuh"
#include "lbvh/dataset.hpp"
#include "lbvh/device_tree.cuh"
#include "lbvh/query.hpp"
#include "lbvh/validate.hpp"

#include <cuda_runtime.h>
#include <thrust/device_vector.h>

#include <climits>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace lbvh;

static void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + " failed with " + cudaGetErrorString(status));
}

static Aabb point(float x) {
    return {{x, 0, 0}, {x, 0, 0}};
}

static void upload_and_build(const std::vector<Aabb>& boxes, DeviceTree& output, cudaStream_t stream) {
    CHECK(output.view().count == boxes.size());
    for (const Aabb& box : boxes)
        if (!valid(box)) throw std::invalid_argument("invalid AABB before upload");

    thrust::device_vector<Aabb> input(boxes.size());
    Aabb* data = thrust::raw_pointer_cast(input.data());
    const auto bytes = boxes.size() * sizeof(Aabb);
    if (bytes)
        check_cuda(cudaMemcpyAsync(data, boxes.data(), bytes, cudaMemcpyHostToDevice, stream), "upload");
    // A fresh singleton ID is already zero. Make the required write observable.
    if (boxes.size() == 1)
        check_cuda(cudaMemsetAsync(output.buffers().sorted_ids, 0xff, sizeof(Index), stream),
                   "prefill singleton ID");
    build_c1(data, output.buffers(), stream);
    check_cuda(cudaStreamQuery(stream), "C1 completion check");
    if (bytes) {
        std::vector<Aabb> after(boxes.size());
        check_cuda(cudaMemcpy(after.data(), data, bytes, cudaMemcpyDeviceToHost), "input download");
        CHECK(std::memcmp(after.data(), boxes.data(), bytes) == 0);
    }
}

static void check_rejections(cudaStream_t stream) {
    auto reject = [](const char* name, auto action) {
        try {
            action();
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error(std::string("accepted ") + name);
    };
    DeviceTree output(2);
    for (const auto bad : {point(std::numeric_limits<float>::infinity()),
                           point(std::numeric_limits<float>::quiet_NaN()),
                           Aabb{{0, 1, 0}, {0, 0, 1}}}) {
        reject("invalid host AABB", [&] { upload_and_build({point(0), bad}, output, stream); });
    }

    thrust::device_vector<Aabb> input(2, point(0));
    const Aabb* data = thrust::raw_pointer_cast(input.data());
    const auto out = output.buffers();
    reject("null input", [&] { build_c1(nullptr, out, stream); });
    reject("null bounds", [&] { build_c1(data, {nullptr, out.branches, out.sorted_ids, 2}, stream); });
    reject("null branches", [&] { build_c1(data, {out.bounds, nullptr, out.sorted_ids, 2}, stream); });
    reject("null IDs", [&] { build_c1(data, {out.bounds, out.branches, nullptr, 2}, stream); });
    try {
        build_c1(nullptr, {nullptr, nullptr, nullptr, Index{INT_MAX} + 1u}, stream);
        CHECK(false);
    } catch (const std::length_error&) {}
}

static std::uint64_t check_tree_and_pairs(const std::vector<Aabb>& boxes, const Tree& tree) {
    validate_tree(boxes, tree);
    const auto cpu = build_cpu(boxes);
    CHECK(tree.sorted_ids == cpu.sorted_ids);
    CHECK(tree.bounds == cpu.bounds);
    // Structural validation alone permits other splits. C1 must match CPU preorder.
    for (std::size_t i = 0; i < cpu.branches.size(); ++i) {
        const auto a = tree.branches[i], b = cpu.branches[i];
        if (a.left != b.left || a.right != b.right || a.first != b.first || a.last != b.last)
            throw std::runtime_error("CPU branch mismatch at node " + std::to_string(i));
    }

    auto input = query_cpu(boxes, tree.view(), QueryOrder::input);
    auto morton = query_cpu(boxes, tree.view(), QueryOrder::morton);
    CHECK(input.pair_count == input.pairs.size());
    CHECK(morton.pair_count == morton.pairs.size());
    if (boxes.size() <= 10000) {
        auto expected = brute_force(boxes);
        validate_pairs(boxes.size(), expected, std::move(input.pairs));
        validate_pairs(boxes.size(), std::move(expected), std::move(morton.pairs));
    } else {
        validate_pairs(boxes.size(), std::move(input.pairs), std::move(morton.pairs));
    }
    return input.pair_count;
}

static void run_suite(bool small, cudaStream_t stream) {
    DeviceTree output(0);
    unsigned builds = 0, exhaustive = 0;
    auto run = [&](const char* name, const std::vector<Aabb>& boxes) {
        try {
            // Consecutive equal-size scenes must overwrite every output field.
            if (output.view().count != boxes.size()) output = DeviceTree(boxes.size());
            upload_and_build(boxes, output, stream);
            const auto pairs = check_tree_and_pairs(boxes, output.download());
            ++builds;
            if (boxes.size() <= 10000) ++exhaustive;
            return pairs;
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string(name) + " N=" + std::to_string(boxes.size()) +
                                     " failed with " + e.what());
        }
    };

    run("empty", {});
    run("singleton", {point(-3)});
    CHECK(run("touching faces", {{{0, 0, 0}, {1, 1, 1}}, {{1, 0, 0}, {2, 1, 1}}}) == 1);
    const auto limit = std::numeric_limits<float>::max();
    run("extreme coordinates", {point(limit), point(-limit), {{-limit, 0, 0}, {limit, 0, 0}}});
    const std::vector<Aabb> example{point(8), point(2), point(-2), point(-1)};
    run("worked example", example);
    run("mirror", {point(-8), point(-2), point(2), point(1)});
    run("rebuild", example);
    // The 1024-leaf left subtree has 512 internal nodes on its deepest level.
    CHECK(run("identical centers", std::vector<Aabb>(1025, point(2))) == 524800);
    if (!small) {
        for (Index n : {255u, 256u, 257u})
            run("block boundary", generate_scene(Distribution::uniform, n, 42));

        // The 100k counts come from the exhaustive seed-42 results in README.md.
        struct Scene { Distribution distribution; const char* name; std::uint64_t pairs_100k; };
        const Scene scenes[] = {{Distribution::uniform, "uniform", 47384},
                                {Distribution::clustered, "clustered", 360529},
                                {Distribution::high_overlap, "high-overlap", 2884604}};
        for (Index n : {1000u, 10000u, 100000u}) {
            for (const auto& scene : scenes) {
                const auto pairs = run(scene.name, generate_scene(scene.distribution, n, 42));
                std::cout << scene.name << " N=" << n << " seed=42 cpu_tree=match pairs=" << pairs
                          << " orders=input,morton reference="
                          << (n == 100000 ? "order-parity+recorded-count" : "brute-force") << '\n';
                if (n == 100000) CHECK(pairs == scene.pairs_100k);
            }
        }
    }
    check_rejections(stream);
    std::cout << "C1 passed builds=" << builds << " exhaustive_scenes=" << exhaustive
              << " full_pair_sets=" << 2 * builds << " input_unchanged=yes\n";
}

int main(int argc, char** argv) {
    const bool small = argc == 2 && std::string(argv[1]) == "--small";
    if (argc != 1 && !small) {
        std::cerr << "Usage: build_c1_test [--small]\n";
        return 2;
    }
    cudaStream_t stream = nullptr;
    int result = 0;
    try {
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream creation");
        run_suite(small, stream);
    } catch (const std::exception& e) {
        std::cerr << "C1 test failed with " << e.what() << '\n';
        result = 1;
    }
    if (stream) {
        const auto status = cudaStreamDestroy(stream);
        if (status != cudaSuccess) {
            std::cerr << "Stream destruction failed with " << cudaGetErrorString(status) << '\n';
            return 1;
        }
    }
    return result;
}
