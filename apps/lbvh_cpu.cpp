#include "lbvh/build.hpp"
#include "lbvh/dataset.hpp"
#include "lbvh/query.hpp"
#include "lbvh/validate.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace lbvh;
using Clock = std::chrono::steady_clock;

struct Options {
    std::string scene = "uniform", input, save_scene, pairs;
    Index n = 1000, seed = 42, runs = 5;
    QueryOrder order = QueryOrder::morton;
    bool verify = false, count_only = false;
};

Index number(const std::string& value) {
    Index result;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("expected an unsigned integer, got " + value);
    return result;
}

Options parse_options(int argc, char** argv) {
    Options opts;
    bool generate = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--verify") { opts.verify = true; continue; }
        if (arg == "--count-only") { opts.count_only = true; continue; }
        if (++i == argc || !*argv[i]) throw std::invalid_argument("missing value for " + arg);
        const std::string value = argv[i];
        if (arg == "--scene") { opts.scene = value; generate = true; }
        else if (arg == "--n") { opts.n = number(value); generate = true; }
        else if (arg == "--seed") { opts.seed = number(value); generate = true; }
        else if (arg == "--runs") opts.runs = number(value);
        else if (arg == "--input") opts.input = value;
        else if (arg == "--save-scene") opts.save_scene = value;
        else if (arg == "--pairs") opts.pairs = value;
        else if (arg == "--order") {
            if (value == "input") opts.order = QueryOrder::input;
            else if (value == "morton") opts.order = QueryOrder::morton;
            else throw std::invalid_argument("unknown query order " + value);
        } else throw std::invalid_argument("unknown option " + arg);
    }
    if (!opts.runs) throw std::invalid_argument("--runs must be positive");
    if (!opts.input.empty() && (generate || !opts.save_scene.empty()))
        throw std::invalid_argument("--input excludes scene generation options");
    if (opts.count_only && (opts.verify || !opts.pairs.empty()))
        throw std::invalid_argument("--verify and --pairs require full output");
    const auto& scene_path = opts.input.empty() ? opts.save_scene : opts.input;
    if (!scene_path.empty() && !opts.pairs.empty()) {
        namespace fs = std::filesystem;
        if (fs::weakly_canonical(fs::absolute(scene_path)) == fs::weakly_canonical(fs::absolute(opts.pairs)) ||
            (fs::exists(scene_path) && fs::exists(opts.pairs) && fs::equivalent(scene_path, opts.pairs)))
            throw std::invalid_argument("scene and pair files must be different");
    }
    return opts;
}

std::ofstream output_file(const std::string& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot open output " + path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    return out;
}

std::vector<Aabb> load_scene(const Options& opts) {
    if (!opts.input.empty()) {
        std::ifstream in(opts.input);
        if (!in) throw std::runtime_error("cannot open input " + opts.input);
        return read_scene(in);
    }
    Distribution distribution;
    if (opts.scene == "uniform") distribution = Distribution::uniform;
    else if (opts.scene == "clustered") distribution = Distribution::clustered;
    else if (opts.scene == "high-overlap") distribution = Distribution::high_overlap;
    else throw std::invalid_argument("unknown scene " + opts.scene);

    auto boxes = generate_scene(distribution, opts.n, opts.seed);
    if (!opts.save_scene.empty()) {
        auto out = output_file(opts.save_scene);
        write_scene(out, boxes);
        out.close();
    }
    return boxes;
}

double median(std::vector<double>& values) {
    std::sort(values.begin(), values.end());
    const auto mid = values.size() / 2;
    return (values[mid] + values[(values.size() - 1) / 2]) * 0.5;
}

void benchmark(const Options& opts) {
    const auto boxes = load_scene(opts);
    const auto capacity = opts.count_only ? 0 : std::numeric_limits<std::size_t>::max();
    std::vector<double> build, query, pipeline;
    std::uint64_t pairs = 0, visits = 0;

    // One untimed warm-up. Keep validation, sorting and file I/O outside the timings.
    for (Index run = 0; ; ++run) {
        const auto start = Clock::now();
        const auto tree = build_cpu(boxes);
        const auto built = Clock::now();
        auto result = query_cpu(boxes, tree.view(), opts.order, capacity);
        const auto done = Clock::now();

        if (run == 0) {
            validate_tree(boxes, tree);
            pairs = result.pair_count;
            visits = result.node_visits;
            continue;
        }
        if (pairs != result.pair_count || visits != result.node_visits)
            throw std::runtime_error("inconsistent results across runs");
        using Ms = std::chrono::duration<double, std::milli>;
        build.push_back(Ms(built - start).count());
        query.push_back(Ms(done - built).count());
        pipeline.push_back(Ms(done - start).count());
        if (run == opts.runs) {
            if (opts.verify) validate_pairs(boxes.size(), brute_force(boxes), result.pairs);
            if (!opts.pairs.empty()) {
                auto out = output_file(opts.pairs);
                std::sort(result.pairs.begin(), result.pairs.end());
                out << "i,j\n";
                for (auto p : result.pairs) out << p.i << ',' << p.j << '\n';
                out.close();
            }
            break;
        }
    }

    const double n = static_cast<double>(boxes.size());
    const double build_ms = median(build), query_ms = median(query);
    std::cout << "scene,n,seed,order,runs,output,pairs,build_ms,query_ms,pipeline_ms,"
                 "build_boxes_per_s,queries_per_s,visits_per_query,verified\n"
              << (opts.input.empty() ? opts.scene : "csv") << ',' << boxes.size() << ','
              << (opts.input.empty() ? std::to_string(opts.seed) : "") << ','
              << (opts.order == QueryOrder::input ? "input" : "morton") << ',' << opts.runs << ','
              << (opts.count_only ? "count" : "full") << ',' << pairs << ','
              << std::fixed << std::setprecision(6)
              << build_ms << ',' << query_ms << ',' << median(pipeline) << ','
              << (build_ms > 0 ? 1000 * n / build_ms : 0) << ','
              << (query_ms > 0 ? 1000 * n / query_ms : 0) << ','
              << (n > 0 ? static_cast<double>(visits) / n : 0) << ','
              << (opts.verify ? "yes" : "no") << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "lbvh_cpu [--scene uniform|clustered|high-overlap --n N --seed S --save-scene FILE]\n"
                     "         [--input FILE] [--order input|morton] [--runs N]\n"
                     "         [--count-only | --verify --pairs FILE]\n"
                     "Defaults: uniform, 1000 boxes, seed 42, Morton queries, 5 runs, full pairs.\n"
                     "Use --input instead of generation flags. --verify runs the exhaustive O(N^2) check.\n";
        return 0;
    }
    try {
        benchmark(parse_options(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "lbvh_cpu: " << e.what() << '\n';
        return 1;
    }
}
