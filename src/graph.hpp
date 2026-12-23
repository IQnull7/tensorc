#pragma once

#include "ast.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tensorc {

enum class OpKind {
    Input,
    Const,
    Add,
    Sub,
    Mul,
    Relu,
    MatMul,
};

struct Node {
    int id = -1;
    OpKind kind = OpKind::Input;
    std::vector<int64_t> shape; // empty = scalar, {d1} = 1D, {d1, d2} = 2D
    std::vector<int> inputs;    // operand node IDs
    std::string name;           // input or assigned variable name (optional)
    float const_val = 0.0f;     // used when kind == OpKind::Const
    bool is_output = false;
};

struct Graph {
    std::vector<Node> nodes;
    std::vector<int> inputs;
    std::vector<int> outputs;
    std::vector<std::string> output_names; // aligned with outputs
};

const char* op_kind_name(OpKind kind);
std::string format_shape(const std::vector<int64_t>& shape);
int64_t shape_numel(const std::vector<int64_t>& shape);

Graph build_graph(const Program& program);
void print_graph(const Graph& graph);

} // namespace tensorc