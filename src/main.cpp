#include "fusion.hpp"
#include "graph.hpp"
#include "interpreter.hpp"
#include "jit.hpp"
#include "lexer.hpp"
#include "parser.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Options {
    std::string path;
    bool emit_graph = false;
    bool emit_llvm = false;
    bool no_opt = false;
    bool no_fuse = false;
    bool verify = false;
    bool bench = false;
    uint64_t seed = 42;
    uint64_t iters = 50;
};

static std::string read_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("failed to open file: " + path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static uint64_t parse_uint64(const std::string& text, const char* flag_name) {
    if (text.empty()) {
        throw std::runtime_error(std::string("invalid ") + flag_name + " value: empty string");
    }
    for (char c : text) {
        if (c < '0' || c > '9') {
            throw std::runtime_error(std::string("invalid ") + flag_name +
                                     " value (expected non-negative integer): " + text);
        }
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long val = std::strtoull(text.c_str(), &end, 10);
    if (errno == ERANGE || end == text.c_str() || *end != '\0') {
        throw std::runtime_error(std::string(flag_name) + " value out of range: " + text);
    }
    return static_cast<uint64_t>(val);
}

static Options parse_args(int argc, char** argv) {
    Options opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--emit-graph") {
            opts.emit_graph = true;
        } else if (arg == "--emit-llvm") {
            opts.emit_llvm = true;
        } else if (arg == "--no-opt") {
            opts.no_opt = true;
        } else if (arg == "--no-fuse") {
            opts.no_fuse = true;
        } else if (arg == "--verify") {
            opts.verify = true;
        } else if (arg == "--bench") {
            opts.bench = true;
        } else if (arg == "--seed") {
            if (i + 1 >= argc) {
                throw std::runtime_error("--seed requires a non-negative integer argument");
            }
            opts.seed = parse_uint64(argv[++i], "--seed");
        } else if (arg == "--iters") {
            if (i + 1 >= argc) {
                throw std::runtime_error("--iters requires a positive integer argument");
            }
            opts.iters = parse_uint64(argv[++i], "--iters");
            if (opts.iters == 0) {
                throw std::runtime_error("--iters must be at least 1");
            }
        } else if (!arg.empty() && arg[0] == '-') {
            throw std::runtime_error("unknown option: " + arg);
        } else if (opts.path.empty()) {
            opts.path = arg;
        } else {
            throw std::runtime_error("unexpected extra argument: " + arg);
        }
    }
    if (opts.path.empty()) {
        throw std::runtime_error(
            "usage: tensorc <program.tc> [--emit-graph] [--emit-llvm] "
            "[--no-opt] [--no-fuse] [--verify] [--bench] [--iters N] [--seed N]");
    }
    return opts;
}

static void print_outputs(const tensorc::Graph& graph,
                          const std::vector<std::vector<float>>& buffers) {
    if (graph.outputs.empty()) {
        std::cout << "(no outputs)\n";
        return;
    }
    std::cout << std::setprecision(6);
    for (std::size_t idx = 0; idx < graph.outputs.size(); ++idx) {
        const int id = graph.outputs[idx];
        const auto& name = graph.output_names[idx];
        const auto& node = graph.nodes[static_cast<std::size_t>(id)];
        const auto& data = buffers[static_cast<std::size_t>(id)];

        float min_val = data[0];
        float max_val = data[0];
        double sum_val = 0.0;
        for (float v : data) {
            if (v < min_val) min_val = v;
            if (v > max_val) max_val = v;
            sum_val += v;
        }

        const std::size_t preview = data.size() < 8 ? data.size() : 8;
        std::cout << "Output " << name << " " << tensorc::format_shape(node.shape) << ": [";
        for (std::size_t i = 0; i < preview; ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << data[i];
        }
        if (data.size() > preview) {
            std::cout << ", ...";
        }
        std::cout << "] (min=" << min_val
                  << ", max=" << max_val
                  << ", sum=" << sum_val << ")\n";
    }
}

static constexpr double kAbsTol = 1e-5;
static constexpr double kRelTol = 1e-5;

struct CompareStats {
    bool ok = true;
    float max_abs_err = 0.0f;
    std::size_t first_bad_index = 0;
};

static CompareStats compare_buffer(const std::vector<float>& ref,
                                   const std::vector<float>& jit,
                                   double atol = kAbsTol,
                                   double rtol = kRelTol) {
    CompareStats stats;
    if (ref.size() != jit.size()) {
        stats.ok = false;
        stats.max_abs_err = std::numeric_limits<float>::infinity();
        return stats;
    }
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const float r = ref[i];
        const float j = jit[i];
        bool close = false;
        float err = 0.0f;
        if (j == r) {
            close = true;
            err = 0.0f;
        } else {
            err = std::fabs(j - r);
            if (std::isfinite(r) && std::isfinite(j)) {
                const double diff = std::fabs(static_cast<double>(j) - static_cast<double>(r));
                const double limit = atol + rtol * std::fabs(static_cast<double>(r));
                close = (diff <= limit);
            }
        }
        if (std::isnan(err) || err > stats.max_abs_err) {
            stats.max_abs_err = err;
        }
        if (!close && stats.ok) {
            stats.ok = false;
            stats.first_bad_index = i;
        }
    }
    return stats;
}

static bool verify_outputs(const tensorc::Graph& graph,
                           const std::vector<std::vector<float>>& ref_bufs,
                           const std::vector<std::vector<float>>& jit_bufs,
                           double atol = kAbsTol,
                           double rtol = kRelTol) {
    if (graph.outputs.empty()) {
        std::cout << "VERIFY PASS (no outputs)\n";
        return true;
    }
    bool all_ok = true;
    for (std::size_t idx = 0; idx < graph.outputs.size(); ++idx) {
        const int id = graph.outputs[idx];
        const auto& name = graph.output_names[idx];
        const auto& ref = ref_bufs[static_cast<std::size_t>(id)];
        const auto& jit = jit_bufs[static_cast<std::size_t>(id)];

        CompareStats stats = compare_buffer(ref, jit, atol, rtol);
        if (!stats.ok) {
            all_ok = false;
            const std::size_t bad = stats.first_bad_index;
            std::cout << "VERIFY FAIL: " << name
                      << " at [" << bad << "]"
                      << " ref=" << ref[bad]
                      << " jit=" << jit[bad]
                      << " (max_abs_err=" << stats.max_abs_err
                      << ", atol=" << atol << ", rtol=" << rtol << ")\n";
        } else {
            std::cout << "VERIFY PASS: " << name
                      << " (max_abs_err=" << stats.max_abs_err
                      << ", atol=" << atol << ", rtol=" << rtol << ")\n";
        }
    }
    return all_ok;
}

static bool compute_max_err(const tensorc::Graph& graph,
                            const std::vector<std::vector<float>>& ref_bufs,
                            const std::vector<std::vector<float>>& test_bufs,
                            double atol,
                            double rtol,
                            float& out_max_err) {
    float max_err = 0.0f;
    bool all_ok = true;
    for (int id : graph.outputs) {
        const auto& ref = ref_bufs[static_cast<std::size_t>(id)];
        const auto& test = test_bufs[static_cast<std::size_t>(id)];
        CompareStats stats = compare_buffer(ref, test, atol, rtol);
        if (std::isnan(stats.max_abs_err) || stats.max_abs_err > max_err) {
            max_err = stats.max_abs_err;
        }
        if (!stats.ok) {
            all_ok = false;
        }
    }
    out_max_err = max_err;
    return all_ok;
}

template <typename Fn>
static std::vector<double> time_runs_us(Fn&& fn, uint64_t warmup, uint64_t iters) {
    using clock = std::chrono::steady_clock;
    for (uint64_t i = 0; i < warmup; ++i) {
        fn();
    }
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    for (uint64_t i = 0; i < iters; ++i) {
        auto t0 = clock::now();
        fn();
        auto t1 = clock::now();
        std::chrono::duration<double, std::micro> dt = t1 - t0;
        samples.push_back(dt.count());
    }
    std::sort(samples.begin(), samples.end());
    return samples;
}

static double median_of_sorted(const std::vector<double>& samples) {
    const std::size_t n = samples.size();
    if (n % 2 == 1) {
        return samples[n / 2];
    }
    return 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
}

static bool run_benchmark(const tensorc::Graph& graph, uint64_t seed, uint64_t iters) {
    const uint64_t warmup = (iters < 5) ? iters : 5;

    std::size_t unfused_kernels = 0;
    for (const auto& node : graph.nodes) {
        if (node.kind != tensorc::OpKind::Input) {
            unfused_kernels++;
        }
    }
    const std::size_t fused_kernels = tensorc::build_fusion_plan(graph).size();

    auto base_bufs = tensorc::allocate_buffers(graph);
    tensorc::fill_random_inputs(graph, base_bufs, seed);

    struct BenchRow {
        std::string mode;
        std::size_t kernels = 0;
        double compile_ms = 0.0;
        bool has_compile_time = false;
        double median_us = 0.0;
        double min_us = 0.0;
        float max_err = 0.0f;
        bool ok = true;
    };
    std::vector<BenchRow> rows;

    // 1. Reference interpreter
    auto ref_bufs = base_bufs;
    auto interp_samples = time_runs_us(
        [&]() { tensorc::run_interpreter(graph, ref_bufs); }, warmup, iters);
    rows.push_back({
        "interpreter",
        unfused_kernels,
        0.0,
        false,
        median_of_sorted(interp_samples),
        interp_samples.front(),
        0.0f,
        true,
    });

    // 2-4. JIT modes
    struct JitMode {
        const char* name;
        bool optimize;
        bool fuse;
        std::size_t kernels;
    };
    const JitMode modes[] = {
        {"jit (no-opt, no-fuse)", false, false, unfused_kernels},
        {"jit (O2, no-fuse)",     true,  false, unfused_kernels},
        {"jit (O2, fused)",       true,  true,  fused_kernels},
    };

    bool all_ok = true;
    for (const auto& m : modes) {
        using clock = std::chrono::steady_clock;
        auto c0 = clock::now();
        tensorc::JitEngine jit(graph, m.optimize, m.fuse);
        auto c1 = clock::now();
        std::chrono::duration<double, std::milli> compile_dt = c1 - c0;

        auto bufs = base_bufs;
        auto samples = time_runs_us([&]() { jit.run(bufs); }, warmup, iters);
        float max_err = 0.0f;
        bool ok = compute_max_err(graph, ref_bufs, bufs, kAbsTol, kRelTol, max_err);
        if (!ok) all_ok = false;
        rows.push_back({
            m.name,
            m.kernels,
            compile_dt.count(),
            true,
            median_of_sorted(samples),
            samples.front(),
            max_err,
            ok,
        });
    }

    const double interp_med = rows[0].median_us;
    const double o2_unfused_med = rows[2].median_us;

    std::cout << "Benchmark (warmup=" << warmup << ", iters=" << iters
              << ", seed=" << seed << ")\n";
    std::cout << std::left << std::setw(24) << "Mode"
              << std::right << std::setw(8) << "Kernels"
              << std::setw(14) << "Compile (ms)"
              << std::setw(14) << "Median (us)"
              << std::setw(12) << "Min (us)"
              << std::setw(12) << "vs interp"
              << std::setw(14) << "vs O2-unfused"
              << std::setw(11) << "MaxErr"
              << "\n";
    std::cout << std::string(109, '-') << "\n";

    for (const auto& r : rows) {
        std::cout << std::left << std::setw(24) << r.mode
                  << std::right << std::setw(8) << r.kernels;

        if (r.has_compile_time) {
            std::ostringstream c_ss;
            c_ss << std::fixed << std::setprecision(2) << r.compile_ms;
            std::cout << std::setw(14) << c_ss.str();
        } else {
            std::cout << std::setw(14) << "-";
        }

        std::cout << std::fixed << std::setprecision(1)
                  << std::setw(14) << r.median_us
                  << std::setw(12) << r.min_us;

        if (r.median_us > 0.0) {
            std::ostringstream s1, s2;
            s1 << std::fixed << std::setprecision(2) << (interp_med / r.median_us) << "x";
            s2 << std::fixed << std::setprecision(2) << (o2_unfused_med / r.median_us) << "x";
            std::cout << std::setw(12) << s1.str()
                      << std::setw(14) << s2.str();
        } else {
            std::cout << std::setw(12) << "-" << std::setw(14) << "-";
        }

        std::ostringstream err_ss;
        err_ss << std::defaultfloat << std::setprecision(2) << r.max_err;
        std::cout << std::setw(11) << err_ss.str();
        if (!r.ok) {
            std::cout << "  FAIL";
        }
        std::cout << "\n";
    }
    return all_ok;
}

int main(int argc, char** argv) {
    Options opts;
    try {
        opts = parse_args(argc, argv);
        std::string source = read_file(opts.path);
        tensorc::Lexer lexer(source);
        auto tokens = lexer.tokenize();
        tensorc::Parser parser(std::move(tokens));
        auto program = parser.parse_program();
        auto graph = tensorc::build_graph(program);

        if (opts.emit_graph) {
            tensorc::print_graph(graph);
            if (!opts.no_fuse) {
                auto plan = tensorc::build_fusion_plan(graph);
                tensorc::print_fusion_plan(graph, plan);
            }
        }

        if (opts.bench) {
            if (opts.no_opt || opts.no_fuse || opts.emit_llvm) {
                std::cerr << "note: --bench compares all 4 modes "
                             "(ignoring --no-opt, --no-fuse, and --emit-llvm)\n";
            }
            return run_benchmark(graph, opts.seed, opts.iters) ? 0 : 1;
        }

        tensorc::JitEngine jit(graph, !opts.no_opt, !opts.no_fuse);
        if (opts.emit_llvm) {
            std::cout << jit.ir();
        }

        if (opts.verify) {
            auto ref_bufs = tensorc::allocate_buffers(graph);
            tensorc::fill_random_inputs(graph, ref_bufs, opts.seed);
            auto jit_bufs = ref_bufs;

            tensorc::run_interpreter(graph, ref_bufs);
            jit.run(jit_bufs);

            print_outputs(graph, jit_bufs);
            if (!verify_outputs(graph, ref_bufs, jit_bufs, kAbsTol, kRelTol)) {
                return 1;
            }
        } else {
            auto buffers = tensorc::allocate_buffers(graph);
            tensorc::fill_random_inputs(graph, buffers, opts.seed);
            jit.run(buffers);
            print_outputs(graph, buffers);
        }
    } catch (const tensorc::CompileError& e) {
        std::cerr << opts.path << ":" << e.line << ":" << e.col
                  << ": error: " << e.what() << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}