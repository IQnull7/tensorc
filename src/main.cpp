#include "fusion.hpp"
#include "graph.hpp"
#include "interpreter.hpp"
#include "jit.hpp"
#include "lexer.hpp"
#include "parser.hpp"

#include <cerrno>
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
    uint64_t seed = 42;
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

static uint64_t parse_seed(const std::string& text) {
    if (text.empty()) {
        throw std::runtime_error("invalid --seed value: empty string");
    }
    for (char c : text) {
        if (c < '0' || c > '9') {
            throw std::runtime_error("invalid --seed value (expected non-negative integer): " + text);
        }
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long val = std::strtoull(text.c_str(), &end, 10);
    if (errno == ERANGE || end == text.c_str() || *end != '\0') {
        throw std::runtime_error("--seed value out of range: " + text);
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
        } else if (arg == "--seed") {
            if (i + 1 >= argc) {
                throw std::runtime_error("--seed requires a non-negative integer argument");
            }
            opts.seed = parse_seed(argv[++i]);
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
            "usage: tensorc <program.tc> [--emit-graph] [--emit-llvm] [--no-opt] [--no-fuse] [--verify] [--seed N]");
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