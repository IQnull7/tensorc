#include "fusion.hpp"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <unordered_set>
#include <utility>

namespace tensorc {

static std::string op_lower(OpKind kind) {
    switch (kind) {
        case OpKind::Input:  return "input";
        case OpKind::Const:  return "const";
        case OpKind::Add:    return "add";
        case OpKind::Sub:    return "sub";
        case OpKind::Mul:    return "mul";
        case OpKind::Relu:   return "relu";
        case OpKind::MatMul: return "matmul";
    }
    return "unknown";
}

static std::string make_group_name(const Graph& graph, const FusionGroup& group) {
    if (group.member_ids.size() == 1) {
        const OpKind kind = graph.nodes[static_cast<std::size_t>(group.root_id)].kind;
        return "k_" + op_lower(kind) + "_" + std::to_string(group.root_id);
    }
    if (group.member_ids.size() <= 5) {
        std::string name = "k_fused";
        for (int id : group.member_ids) {
            const OpKind kind = graph.nodes[static_cast<std::size_t>(id)].kind;
            name += "_" + op_lower(kind);
        }
        name += "_" + std::to_string(group.root_id);
        return name;
    }
    return "k_fused_" + std::to_string(group.root_id);
}

std::vector<FusionGroup> build_fusion_plan(const Graph& graph) {
    const std::size_t n = graph.nodes.size();
    std::vector<int> use_count(n, 0);
    for (const auto& node : graph.nodes) {
        for (int in_id : node.inputs) {
            use_count[static_cast<std::size_t>(in_id)]++;
        }
    }

    std::vector<int> owner(n, -1);
    std::vector<FusionGroup> groups;

    // Build groups in reverse topological order, then reverse for execution order.
    for (std::size_t rev = n; rev > 0; --rev) {
        const int root_id = static_cast<int>(rev - 1);
        const Node& root = graph.nodes[static_cast<std::size_t>(root_id)];

        if (root.kind == OpKind::Input) continue;
        if (root.kind == OpKind::Const && !root.is_output) continue;
        if (owner[static_cast<std::size_t>(root_id)] != -1) continue;

        FusionGroup g;
        g.root_id = root_id;
        g.shape = root.shape;
        if (root.kind == OpKind::MatMul) {
            g.matmul_id = root_id;
        }

        const int gid = static_cast<int>(groups.size());
        owner[static_cast<std::size_t>(root_id)] = gid;
        g.member_ids.push_back(root_id);

        std::vector<int> worklist = {root_id};
        for (std::size_t head = 0; head < worklist.size(); ++head) {
            const int cur_id = worklist[head];
            const Node& cur = graph.nodes[static_cast<std::size_t>(cur_id)];
            // Do not absorb operands of MatMul (requires full random-access tensors).
            if (cur.kind == OpKind::MatMul || cur.kind == OpKind::Const ||
                cur.kind == OpKind::Input) {
                continue;
            }

            for (int p_id : cur.inputs) {
                const auto p_idx = static_cast<std::size_t>(p_id);
                const Node& p = graph.nodes[p_idx];
                if (p.kind == OpKind::Input || p.kind == OpKind::Const) continue;
                if (owner[p_idx] != -1) continue;
                if (p.is_output) continue;
                if (use_count[p_idx] != 1) continue;
                if (p.shape != g.shape) continue;
                if (p.kind == OpKind::MatMul) {
                    if (g.matmul_id != -1) continue;
                    g.matmul_id = p_id;
                }
                owner[p_idx] = gid;
                g.member_ids.push_back(p_id);
                worklist.push_back(p_id);
            }
        }

        std::sort(g.member_ids.begin(), g.member_ids.end());

        std::unordered_set<int> member_set(g.member_ids.begin(), g.member_ids.end());
        std::unordered_set<int> seen_ext;
        for (int m_id : g.member_ids) {
            for (int in_id : graph.nodes[static_cast<std::size_t>(m_id)].inputs) {
                if (member_set.count(in_id) > 0) continue;
                if (graph.nodes[static_cast<std::size_t>(in_id)].kind == OpKind::Const) continue;
                if (seen_ext.insert(in_id).second) {
                    g.external_inputs.push_back(in_id);
                }
            }
        }

        g.fn_name = make_group_name(graph, g);
        groups.push_back(std::move(g));
    }

    std::reverse(groups.begin(), groups.end());
    return groups;
}

void print_fusion_plan(const Graph& graph, const std::vector<FusionGroup>& plan) {
    std::size_t eliminated = 0;
    for (const auto& g : plan) {
        eliminated += g.member_ids.size() - 1;
    }
    std::size_t inlined_consts = 0;
    for (const auto& node : graph.nodes) {
        if (node.kind == OpKind::Const && !node.is_output) {
            inlined_consts++;
        }
    }

    std::cout << "Fusion plan: " << plan.size() << " kernel(s), "
              << eliminated << " intermediate(s) eliminated";
    if (inlined_consts > 0) {
        std::cout << ", " << inlined_consts << " const(s) inlined";
    }
    std::cout << "\n";

    for (const auto& g : plan) {
        std::cout << "  @" << g.fn_name << " " << format_shape(g.shape) << " = { ";
        for (std::size_t i = 0; i < g.member_ids.size(); ++i) {
            if (i > 0) std::cout << ", ";
            const int id = g.member_ids[i];
            std::cout << "%" << id << " ("
                      << op_kind_name(graph.nodes[static_cast<std::size_t>(id)].kind)
                      << ")";
        }
        std::cout << " } -> %" << g.root_id;
        if (!g.external_inputs.empty()) {
            std::cout << "; ext: [";
            for (std::size_t i = 0; i < g.external_inputs.size(); ++i) {
                if (i > 0) std::cout << ", ";
                std::cout << "%" << g.external_inputs[i];
            }
            std::cout << "]";
        }
        std::cout << "\n";
    }
}

} // namespace tensorc