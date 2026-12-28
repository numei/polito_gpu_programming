#include "lbvh/build_c1.cuh"
#include "lbvh/morton.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <thrust/device_vector.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <climits>
#include <stdexcept>
#include <string>

namespace lbvh {
namespace {

using Key = std::uint64_t;
constexpr Index block_size = 256;

Index blocks(Index count) {
    return (count + block_size - 1) / block_size;
}

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + " failed with " + cudaGetErrorString(result));
}

struct MergeBoxes {
    LBVH_HD Aabb operator()(Aabb a, Aabb b) const { return merge(a, b); }
};

struct QueueStatus {
    Index tail; // Exclusive end of all scheduled internal nodes, across all levels.
    Index overflow;
};

struct Level {
    Index begin, end; // Half-open interval in the work list.
};

__global__ void encode_keys(const Aabb* boxes, const Aabb* scene, Key* keys, Index n) {
    const Index id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < n) keys[id] = morton_key(boxes[id], *scene, id);
}

__global__ void initialize_leaves(const Aabb* boxes, const Key* keys, TreeBuffers out,
                                  Index* work, QueueStatus* status) {
    const Index rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= out.count) return;

    // The low 32 bits carry the original ID. Gather boxes in Morton order
    // while leaving the input unchanged for input-order traversal.
    const Index id = static_cast<Index>(keys[rank]);
    out.sorted_ids[rank] = id;
    out.bounds[out.view().leaf_node(rank)] = boxes[id];

    // Only N >= 2 reaches this kernel. The next launch consumes the root.
    if (rank == 0) {
        out.branches[0] = {invalid_index, invalid_index, 0, out.count - 1};
        work[0] = 0;
        *status = {1, 0};
    }
}

// As in build_cpu, the highest differing endpoint bit divides the sorted
// range. Comparing XORs tests which endpoint shares that bit with mid.
// Include the ID bits so identical Morton codes still split unambiguously.
__device__ Index find_split(const Key* keys, Index first, Index last) {
    const Key low = keys[first], high = keys[last];
    while (last - first > 1) {
        const Index mid = first + (last - first) / 2;
        const Key key = keys[mid];
        if ((key ^ low) < (key ^ high))
            first = mid;
        else
            last = mid;
    }
    return first;
}

__global__ void expand_level(const Key* keys, TreeBuffers out, Index* work,
                             Level level, QueueStatus* status) {
    const Index slot = level.begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= level.end) return;

    const Index parent = work[slot];
    const Index first = out.branches[parent].first;
    const Index last = out.branches[parent].last;
    const Index split = find_split(keys, first, last);
    const bool left_internal = first < split;
    const bool right_internal = split + 1 < last;

    // In preorder the left subtree uses L-1 internal IDs for L leaves.
    // The right subtree therefore starts at parent+L, regardless of which
    // thread wins the queue reservation. Singleton children use leaf IDs.
    const Index left_size = split - first + 1;
    const Index left = left_internal ? parent + 1 : out.view().leaf_node(first);
    const Index right = right_internal ? parent + left_size : out.view().leaf_node(last);
    out.branches[parent] = {left, right, first, last};

    const Index children = left_internal + right_internal;
    if (!children) return;

    // Reserve adjacent slots once per parent. Threads only read the frozen
    // level above. Kernel completion publishes all writes to the next grid.
    Index next = atomicAdd(&status->tail, children);
    const Index capacity = out.count - 1;
    if (next > capacity || children > capacity - next) {
        atomicExch(&status->overflow, 1u);
        return;
    }
    if (left_internal) {
        out.branches[left] = {invalid_index, invalid_index, first, split};
        work[next++] = left;
    }
    if (right_internal) {
        out.branches[right] = {invalid_index, invalid_index, split + 1, last};
        work[next] = right;
    }
}

__global__ void merge_level(TreeBuffers out, const Index* work, Level level) {
    const Index slot = level.begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= level.end) return;

    const Index node = work[slot];
    const Branch b = out.branches[node];
    out.bounds[node] = merge(out.bounds[b.left], out.bounds[b.right]);
}

void build_levels(const Key* keys, TreeBuffers out, Index* work,
                  QueueStatus* status, cudaStream_t stream) {
    std::array<Level, max_tree_depth> levels;
    Index depth = 0;
    Level current{0, 1};
    // A full queue may still contain an unprocessed final level.
    while (current.begin < current.end) {
        if (depth == levels.size()) throw std::overflow_error("C1 tree exceeds maximum depth");
        levels[depth++] = current;
        expand_level<<<blocks(current.end - current.begin), block_size, 0, stream>>>(
            keys, out, work, current, status);
        check(cudaGetLastError(), "expand_level");

        QueueStatus host;
        check(cudaMemcpyAsync(&host, status, sizeof(host), cudaMemcpyDeviceToHost, stream),
              "read C1 queue status");
        check(cudaStreamSynchronize(stream), "complete C1 level");
        if (host.overflow || host.tail < current.end || host.tail > out.count - 1)
            throw std::overflow_error("invalid C1 work list tail");
        current = {current.end, host.tail};
    }
    if (current.begin != out.count - 1)
        throw std::runtime_error("C1 did not process every internal node");

    // Leaves are already initialized. Same-stream launch order ensures that
    // both child bounds are ready before the next shallower level reads them.
    while (depth) {
        const Level level = levels[--depth];
        merge_level<<<blocks(level.end - level.begin), block_size, 0, stream>>>(out, work, level);
        check(cudaGetLastError(), "merge_level");
    }
}

} // namespace

void build_c1(const Aabb* d_boxes, TreeBuffers out, cudaStream_t stream) {
    const Index n = out.count;
    if (n > INT_MAX) throw std::length_error("C1 exceeds the signed CUB item count");
    if (n && (!d_boxes || !out.bounds || !out.sorted_ids || (n > 1 && !out.branches)))
        throw std::invalid_argument("missing C1 device buffer");

    if (n < 2) {
        if (n == 1) {
            check(cudaMemcpyAsync(out.bounds, d_boxes, sizeof(Aabb), cudaMemcpyDeviceToDevice, stream),
                  "copy singleton box");
            check(cudaMemsetAsync(out.sorted_ids, 0, sizeof(Index), stream), "set singleton ID");
        }
        check(cudaStreamSynchronize(stream), "complete trivial C1 build");
        return;
    }

    const int count = static_cast<int>(n);
    thrust::device_vector<Aabb> scene(1);
    thrust::device_vector<Key> keys(n), sorted(n);
    thrust::device_vector<Index> work(n - 1);
    thrust::device_vector<QueueStatus> status(1);

    // Query CUB for both sizes before launching. The two operations execute
    // sequentially on stream and can safely share a single scratch allocation.
    constexpr Aabb identity{{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
    std::size_t reduce_bytes = 0, sort_bytes = 0;
    check(cub::DeviceReduce::Reduce(nullptr, reduce_bytes, d_boxes, scene.data().get(),
                                    count, MergeBoxes{}, identity, stream), "size scene reduction");
    check(cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, keys.data().get(), sorted.data().get(),
                                        count, 0, 64, stream), "size key sort");
    thrust::device_vector<unsigned char> scratch(std::max(reduce_bytes, sort_bytes));

    check(cub::DeviceReduce::Reduce(scratch.data().get(), reduce_bytes, d_boxes, scene.data().get(),
                                    count, MergeBoxes{}, identity, stream), "reduce scene bounds");
    encode_keys<<<blocks(n), block_size, 0, stream>>>(d_boxes, scene.data().get(), keys.data().get(), n);
    check(cudaGetLastError(), "encode_keys");
    check(cub::DeviceRadixSort::SortKeys(scratch.data().get(), sort_bytes, keys.data().get(),
                                        sorted.data().get(), count, 0, 64, stream), "sort Morton keys");

    initialize_leaves<<<blocks(n), block_size, 0, stream>>>(
        d_boxes, sorted.data().get(), out, work.data().get(), status.data().get());
    check(cudaGetLastError(), "initialize_leaves");
    build_levels(sorted.data().get(), out, work.data().get(), status.data().get(), stream);
    check(cudaStreamSynchronize(stream), "complete C1 bounds");
}

} // namespace lbvh
