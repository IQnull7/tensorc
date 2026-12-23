#pragma once

#include "graph.hpp"

#include <cstdint>
#include <vector>

namespace tensorc {

// Allocates one float32 buffer per graph node (sized to shape_numel), zero-initialized.
std::vector<std::vector<float>> allocate_buffers(const Graph& graph);

// Fills all Input node buffers with deterministic random floats in [-1, 1).
void fill_random_inputs(const Graph& graph,
                        std::vector<std::vector<float>>& buffers,
                        uint64_t seed);

// Evaluates every node in topological order, reading operands from buffers
// and writing each computed node's result into buffers[node.id].
void run_interpreter(const Graph& graph,
                     std::vector<std::vector<float>>& buffers);

} // namespace tensorc