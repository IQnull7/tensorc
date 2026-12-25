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

static bool verify_outputs(const tensorc::Graph& graph,
                           const std::vector<std::vector<float>>& ref_bufs,
                           const std::vector<std::vector<float>>& jit_bufs,
                           float tol) {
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

        float max_err = 0.0f;
        std::size_t bad_index = 0;
        bool failed = false;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            float err = std::fabs(jit[i] - ref[i]);
            if (std::isnan(err) || err > max_err) {
                max_err = err;
            }
            if (!(err <= tol)) {
                if (!failed) {
                    bad_index = i;
                    failed = true;
                }
            }
        }
        if (failed) {
            all_ok = false;
            std::cout << "VERIFY FAIL: " << name
                      << " at [" << bad_index << "]"
                      << " ref=" << ref[bad_index]
                      << " jit=" << jit[bad_index]
                      << " (max_abs_err=" << max_err << ", tol=" << tol << ")\n";
        } else {
            std::cout << "VERIFY PASS: " << name
                      << " (max_abs_err=" << max_err << ", tol=" << tol << ")\n";
        }
    }
    return all_ok;
}

static bool compute_max_err(const tensorc::Graph& graph,
                            const std::vector<std::vector<float>>& ref_bufs,
                            const std::vector<std::vector<float>>& test_bufs,
                            float tol,
                            float& out_max_err) {
    float max_err = 0.0f;
    bool all_ok = true;
    for (int id : graph.outputs) {
        const auto& ref = ref_bufs[static_cast<std::size_t>(id)];
        const auto& test = test_bufs[static_cast<std::size_t>(id)];
        for (std::size_t i = 0; i < ref.size(); ++i) {
            float err = std::fabs(test[i] - ref[i]);
            if (std::isnan(err) || err > max_err) {
                max_err = err;
            }
            if (!(err <= tol)) {
                all_ok = false;
            }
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
    constexpr float kTol = 1e-5f;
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
        tensorc::JitEngine jit(graph, m.optimize, m.fuse);
        auto bufs = base_bufs;
        auto samples = time_runs_us([&]() { jit.run(bufs); }, warmup, iters);
        float max_err = 0.0f;
        bool ok = compute_max_err(graph, ref_bufs, bufs, kTol, max_err);
        if (!ok) all_ok = false;
        rows.push_back({
            m.name,
            m.kernels,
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
              << std::setw(14) << "Median (us)"
              << std::setw(12) << "Min (us)"
              << std::setw(12) << "vs interp"
              << std::setw(14) << "vs O2-unfused"
              << std::setw(11) << "MaxErr"
              << "\n";
    std::cout << std::string(95, '-') << "\n";

    for (const auto& r : rows) {
        std::cout << std::left << std::setw(24) << r.mode
                  << std::right << std::setw(8) << r.kernels
                  << std::fixed << std::setprecision(1)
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
            if (!verify_outputs(graph, ref_bufs, jit_bufs, 1e-5f)) {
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