#include "graph.hpp"
#include "lexer.hpp"
#include "parser.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

struct Options {
    std::string path;
    bool emit_graph = false;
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

static Options parse_args(int argc, char** argv) {
    Options opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--emit-graph") {
            opts.emit_graph = true;
        } else if (!arg.empty() && arg[0] == '-') {
            throw std::runtime_error("unknown option: " + arg);
        } else if (opts.path.empty()) {
            opts.path = arg;
        } else {
            throw std::runtime_error("unexpected extra argument: " + arg);
        }
    }
    if (opts.path.empty()) {
        throw std::runtime_error("usage: tensorc <program.tc> [--emit-graph]");
    }
    return opts;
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
        } else {
            std::cout << "OK: " << graph.nodes.size() << " nodes, "
                      << graph.inputs.size() << " inputs, "
                      << graph.outputs.size() << " outputs\n";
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