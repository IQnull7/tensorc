#include "interpreter.hpp"

#include <cstddef>
#include <random>
#include <stdexcept>

namespace tensorc {

std::vector<std::vector<float>> allocate_buffers(const Graph& graph) {
    std::vector<std::vector<float>> buffers(graph.nodes.size());
    for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
        auto count = static_cast<std::size_t>(shape_numel(graph.nodes[i].shape));
        buffers[i].assign(count, 0.0f);
    }
    return buffers;
}

void fill_random_inputs(const Graph& graph,
                        std::vector<std::vector<float>>& buffers,
                        uint64_t seed) {
    if (buffers.size() != graph.nodes.size()) {
        throw std::runtime_error("buffer count does not match graph node count");
    }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int id : graph.inputs) {
        for (float& v : buffers[static_cast<std::size_t>(id)]) {
            v = dist(rng);
        }
    }
}

static void eval_elementwise(const Node& node,
                             const Graph& graph,
                             std::vector<std::vector<float>>& buffers) {
    const Node& lhs_node = graph.nodes[static_cast<std::size_t>(node.inputs[0])];
    const Node& rhs_node = graph.nodes[static_cast<std::size_t>(node.inputs[1])];
    const auto& a = buffers[static_cast<std::size_t>(lhs_node.id)];
    const auto& b = buffers[static_cast<std::size_t>(rhs_node.id)];
    auto& out = buffers[static_cast<std::size_t>(node.id)];

    const bool a_scalar = lhs_node.shape.empty();
    const bool b_scalar = rhs_node.shape.empty();

    for (std::size_t i = 0; i < out.size(); ++i) {
        const float av = a_scalar ? a[0] : a[i];
        const float bv = b_scalar ? b[0] : b[i];
        switch (node.kind) {
            case OpKind::Add: out[i] = av + bv; break;
            case OpKind::Sub: out[i] = av - bv; break;
            case OpKind::Mul: out[i] = av * bv; break;
            default:
                throw std::runtime_error("internal error: non-binary elementwise op");
        }
    }
}

static void eval_matmul(const Node& node,
                        const Graph& graph,
                        std::vector<std::vector<float>>& buffers) {
    const auto& lhs_shape = graph.nodes[static_cast<std::size_t>(node.inputs[0])].shape;
    const auto& rhs_shape = graph.nodes[static_cast<std::size_t>(node.inputs[1])].shape;
    const auto& a = buffers[static_cast<std::size_t>(node.inputs[0])];
    const auto& b = buffers[static_cast<std::size_t>(node.inputs[1])];
    auto& out = buffers[static_cast<std::size_t>(node.id)];

    const auto M = static_cast<std::size_t>(lhs_shape[0]);
    const auto K = static_cast<std::size_t>(lhs_shape[1]);

    if (rhs_shape.size() == 1) {
        // Matrix-vector: [M, K] @ [K] -> [M]
        for (std::size_t i = 0; i < M; ++i) {
            float acc = 0.0f;
            for (std::size_t k = 0; k < K; ++k) {
                acc += a[i * K + k] * b[k];
            }
            out[i] = acc;
        }
    } else {
        // Matrix-matrix: [M, K] @ [K, N] -> [M, N]
        const auto N = static_cast<std::size_t>(rhs_shape[1]);
        for (std::size_t i = 0; i < M; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (std::size_t k = 0; k < K; ++k) {
                    acc += a[i * K + k] * b[k * N + j];
                }
                out[i * N + j] = acc;
            }
        }
    }
}

void run_interpreter(const Graph& graph,
                     std::vector<std::vector<float>>& buffers) {
    if (buffers.size() != graph.nodes.size()) {
        throw std::runtime_error("buffer count does not match graph node count");
    }

    for (const auto& node : graph.nodes) {
        switch (node.kind) {
            case OpKind::Input:
                break;
            case OpKind::Const:
                buffers[static_cast<std::size_t>(node.id)][0] = node.const_val;
                break;
            case OpKind::Add:
            case OpKind::Sub:
            case OpKind::Mul:
                eval_elementwise(node, graph, buffers);
                break;
            case OpKind::Relu: {
                const auto& in = buffers[static_cast<std::size_t>(node.inputs[0])];
                auto& out = buffers[static_cast<std::size_t>(node.id)];
                for (std::size_t i = 0; i < out.size(); ++i) {
                    out[i] = (in[i] > 0.0f) ? in[i] : 0.0f;
                }
                break;
            }
            case OpKind::MatMul:
                eval_matmul(node, graph, buffers);
                break;
        }
    }
}

} // namespace tensorc