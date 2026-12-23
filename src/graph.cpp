#include "graph.hpp"

#include "lexer.hpp"

#include <iostream>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace tensorc {

const char* op_kind_name(OpKind kind) {
    switch (kind) {
        case OpKind::Input:  return "Input";
        case OpKind::Const:  return "Const";
        case OpKind::Add:    return "Add";
        case OpKind::Sub:    return "Sub";
        case OpKind::Mul:    return "Mul";
        case OpKind::Relu:   return "Relu";
        case OpKind::MatMul: return "MatMul";
    }
    return "Unknown";
}

std::string format_shape(const std::vector<int64_t>& shape) {
    if (shape.empty()) {
        return "scalar";
    }
    std::ostringstream ss;
    ss << "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << shape[i];
    }
    ss << "]";
    return ss.str();
}

int64_t shape_numel(const std::vector<int64_t>& shape) {
    int64_t total = 1;
    for (int64_t d : shape) {
        total *= d;
    }
    return total;
}

static void check_shape_size(const std::vector<int64_t>& shape, int line, int col) {
    int64_t total = 1;
    for (int64_t d : shape) {
        if (d > 0 && total > std::numeric_limits<int64_t>::max() / d) {
            throw CompileError(line, col,
                               "tensor shape is too large: " + format_shape(shape));
        }
        total *= d;
    }
}

static int add_node(Graph& graph, Node node) {
    int id = static_cast<int>(graph.nodes.size());
    node.id = id;
    graph.nodes.push_back(std::move(node));
    return id;
}

static std::vector<int64_t> infer_elementwise_shape(
    const std::vector<int64_t>& lhs,
    const std::vector<int64_t>& rhs,
    int line,
    int col) {
    if (lhs.empty()) return rhs;
    if (rhs.empty()) return lhs;
    if (lhs == rhs) return lhs;
    throw CompileError(line, col,
                       "elementwise shape mismatch: " +
                           format_shape(lhs) + " vs " + format_shape(rhs));
}

static std::vector<int64_t> infer_matmul_shape(
    const std::vector<int64_t>& lhs,
    const std::vector<int64_t>& rhs,
    int line,
    int col) {
    if (lhs.size() != 2 || (rhs.size() != 1 && rhs.size() != 2)) {
        throw CompileError(line, col,
                           "matmul '@' expects [M, K] @ [K] or [M, K] @ [K, N], got " +
                               format_shape(lhs) + " @ " + format_shape(rhs));
    }
    if (lhs[1] != rhs[0]) {
        throw CompileError(line, col,
                           "matmul inner dimension mismatch: " +
                               format_shape(lhs) + " @ " + format_shape(rhs));
    }
    std::vector<int64_t> out;
    if (rhs.size() == 1) {
        out = {lhs[0]};
    } else {
        out = {lhs[0], rhs[1]};
    }
    check_shape_size(out, line, col);
    return out;
}

static int lower_expr(const Expr& expr,
                      Graph& graph,
                      const std::unordered_map<std::string, int>& env) {
    switch (expr.kind) {
        case ExprKind::Number: {
            Node n;
            n.kind = OpKind::Const;
            n.shape = {};
            n.const_val = expr.value;
            return add_node(graph, std::move(n));
        }
        case ExprKind::Var: {
            auto it = env.find(expr.name);
            if (it == env.end()) {
                throw CompileError(expr.line, expr.col,
                                   "unknown name '" + expr.name + "'");
            }
            return it->second;
        }
        case ExprKind::Relu: {
            int in_id = lower_expr(*expr.lhs, graph, env);
            // Copy shape before pushing a new node (vector may reallocate).
            std::vector<int64_t> shape = graph.nodes[in_id].shape;
            Node n;
            n.kind = OpKind::Relu;
            n.shape = std::move(shape);
            n.inputs = {in_id};
            return add_node(graph, std::move(n));
        }
        case ExprKind::Binary: {
            int lhs_id = lower_expr(*expr.lhs, graph, env);
            int rhs_id = lower_expr(*expr.rhs, graph, env);
            std::vector<int64_t> lhs_shape = graph.nodes[lhs_id].shape;
            std::vector<int64_t> rhs_shape = graph.nodes[rhs_id].shape;

            Node n;
            switch (expr.op) {
                case BinOp::Add:
                    n.kind = OpKind::Add;
                    n.shape = infer_elementwise_shape(lhs_shape, rhs_shape, expr.line, expr.col);
                    break;
                case BinOp::Sub:
                    n.kind = OpKind::Sub;
                    n.shape = infer_elementwise_shape(lhs_shape, rhs_shape, expr.line, expr.col);
                    break;
                case BinOp::Mul:
                    n.kind = OpKind::Mul;
                    n.shape = infer_elementwise_shape(lhs_shape, rhs_shape, expr.line, expr.col);
                    break;
                case BinOp::MatMul:
                    n.kind = OpKind::MatMul;
                    n.shape = infer_matmul_shape(lhs_shape, rhs_shape, expr.line, expr.col);
                    break;
            }
            n.inputs = {lhs_id, rhs_id};
            return add_node(graph, std::move(n));
        }
    }
    throw CompileError(expr.line, expr.col, "internal error: unknown expression kind");
}

Graph build_graph(const Program& program) {
    Graph graph;
    std::unordered_map<std::string, int> env;
    std::unordered_set<std::string> declared_outputs;

    for (const auto& stmt : program.stmts) {
        switch (stmt.kind) {
            case StmtKind::Input: {
                if (env.count(stmt.name) > 0) {
                    throw CompileError(stmt.line, stmt.col,
                                       "name '" + stmt.name + "' is already defined");
                }
                check_shape_size(stmt.dims, stmt.line, stmt.col);
                Node n;
                n.kind = OpKind::Input;
                n.shape = stmt.dims;
                n.name = stmt.name;
                int id = add_node(graph, std::move(n));
                graph.inputs.push_back(id);
                env[stmt.name] = id;
                break;
            }
            case StmtKind::Assign: {
                if (env.count(stmt.name) > 0) {
                    throw CompileError(stmt.line, stmt.col,
                                       "name '" + stmt.name + "' is already assigned");
                }
                // Lower RHS before inserting stmt.name so 'y = y + 1' fails cleanly.
                int id = lower_expr(*stmt.expr, graph, env);
                if (graph.nodes[id].name.empty()) {
                    graph.nodes[id].name = stmt.name;
                }
                env[stmt.name] = id;
                break;
            }
            case StmtKind::Output: {
                auto it = env.find(stmt.name);
                if (it == env.end()) {
                    throw CompileError(stmt.line, stmt.col,
                                       "unknown output name '" + stmt.name + "'");
                }
                if (!declared_outputs.insert(stmt.name).second) {
                    throw CompileError(stmt.line, stmt.col,
                                       "output '" + stmt.name + "' is already declared");
                }
                int id = it->second;
                graph.nodes[id].is_output = true;
                graph.outputs.push_back(id);
                graph.output_names.push_back(stmt.name);
                break;
            }
        }
    }
    return graph;
}

void print_graph(const Graph& graph) {
    std::cout << "Graph:\n";
    for (const auto& node : graph.nodes) {
        std::cout << "  %" << node.id << " = " << op_kind_name(node.kind);
        if (node.kind == OpKind::Input) {
            std::cout << " " << node.name << " " << format_shape(node.shape);
        } else if (node.kind == OpKind::Const) {
            std::cout << " " << node.const_val << " " << format_shape(node.shape);
        } else {
            std::cout << "(";
            for (std::size_t i = 0; i < node.inputs.size(); ++i) {
                if (i > 0) std::cout << ", ";
                std::cout << "%" << node.inputs[i];
            }
            std::cout << ") " << format_shape(node.shape);
        }
        if (!node.name.empty() && node.kind != OpKind::Input) {
            std::cout << "  # " << node.name;
        }
        if (node.is_output) {
            std::cout << " [output]";
        }
        std::cout << "\n";
    }
    if (!graph.outputs.empty()) {
        std::cout << "Outputs: ";
        for (std::size_t i = 0; i < graph.outputs.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << "%" << graph.outputs[i] << " (" << graph.output_names[i] << ")";
        }
        std::cout << "\n";
    }
}

} // namespace tensorc