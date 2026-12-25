#pragma once

#include "graph.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tensorc {

struct FusionGroup {
    int root_id = -1;
    std::vector<int> member_ids;      // topologically sorted node IDs (ends with root_id)
    std::vector<int> external_inputs; // deduplicated operand node IDs outside group (no Const)
    int matmul_id = -1;               // -1 for elementwise-only groups
    std::vector<int64_t> shape;       // matches graph.nodes[root_id].shape
    std::string fn_name;
};

std::vector<FusionGroup> build_fusion_plan(const Graph& graph);
void print_fusion_plan(const Graph& graph, const std::vector<FusionGroup>& plan);

} // namespace tensorc