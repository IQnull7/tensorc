#include "jit.hpp"

#include "fusion.hpp"

#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tensorc {

using RunFn = void (*)(float**);

struct JitEngine::Impl {
    std::unique_ptr<llvm::orc::LLJIT> jit;
    RunFn run_fn = nullptr;
    std::size_t node_count = 0;
    std::string ir_text;
};

static void init_native_target_once() {
    static bool initialized = false;
    if (!initialized) {
        llvm::InitializeNativeTarget();
        llvm::InitializeNativeTargetAsmPrinter();
        initialized = true;
    }
}

static void verify_module_or_throw(const llvm::Module& mod, const char* stage) {
    std::string verify_err;
    llvm::raw_string_ostream os(verify_err);
    if (llvm::verifyModule(mod, &os)) {
        os.flush();
        throw std::runtime_error(std::string("LLVM IR verification failed (") +
                                 stage + "):\n" + verify_err);
    }
}

static void optimize_module(llvm::Module& mod, llvm::TargetMachine* tm) {
    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;

    llvm::PassBuilder pb(tm);
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);

    llvm::ModulePassManager mpm =
        pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O2);
    mpm.run(mod, mam);
}

static llvm::Function* create_kernel_fn(llvm::Module& mod,
                                        llvm::LLVMContext& ctx,
                                        const std::string& name,
                                        unsigned ptr_param_count) {
    llvm::Type* ptr_ty = llvm::PointerType::getUnqual(ctx);
    std::vector<llvm::Type*> params(ptr_param_count, ptr_ty);
    auto* fn_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), params, false);
    auto* fn = llvm::Function::Create(
        fn_ty, llvm::Function::ExternalLinkage, name, &mod);
    fn->addFnAttr(llvm::Attribute::NoInline);
    for (unsigned i = 0; i < ptr_param_count; ++i) {
        fn->addParamAttr(i, llvm::Attribute::NoAlias);
    }
    return fn;
}

template <typename BodyEmitter>
static void emit_loop_or_scalar(llvm::Function* fn,
                                llvm::LLVMContext& ctx,
                                int64_t numel,
                                BodyEmitter&& emit_body) {
    llvm::IRBuilder<> b(ctx);
    auto* entry_bb = llvm::BasicBlock::Create(ctx, "entry", fn);

    if (numel == 1) {
        b.SetInsertPoint(entry_bb);
        emit_body(b, nullptr);
        b.CreateRetVoid();
        return;
    }

    auto* header_bb = llvm::BasicBlock::Create(ctx, "loop.header", fn);
    auto* body_bb = llvm::BasicBlock::Create(ctx, "loop.body", fn);
    auto* exit_bb = llvm::BasicBlock::Create(ctx, "exit", fn);

    llvm::Type* i64_ty = b.getInt64Ty();
    b.SetInsertPoint(entry_bb);
    b.CreateBr(header_bb);

    b.SetInsertPoint(header_bb);
    auto* i_phi = b.CreatePHI(i64_ty, 2, "i");
    i_phi->addIncoming(b.getInt64(0), entry_bb);
    llvm::Value* cond = b.CreateICmpSLT(i_phi, b.getInt64(numel), "cond");
    b.CreateCondBr(cond, body_bb, exit_bb);

    b.SetInsertPoint(body_bb);
    emit_body(b, i_phi);
    llvm::Value* i_next = b.CreateAdd(i_phi, b.getInt64(1), "i.next", true, true);
    i_phi->addIncoming(i_next, body_bb);
    b.CreateBr(header_bb);

    b.SetInsertPoint(exit_bb);
    b.CreateRetVoid();
}

// --- Unfused emitters (used when --no-fuse is passed) ---

static llvm::Function* emit_const_kernel(llvm::Module& mod,
                                         llvm::LLVMContext& ctx,
                                         const Node& node) {
    llvm::Function* fn = create_kernel_fn(
        mod, ctx, "k_const_" + std::to_string(node.id), 1);
    llvm::Value* out_ptr = fn->getArg(0);
    out_ptr->setName("out");

    llvm::IRBuilder<> b(ctx);
    auto* entry = llvm::BasicBlock::Create(ctx, "entry", fn);
    b.SetInsertPoint(entry);
    llvm::Value* val = llvm::ConstantFP::get(
        b.getFloatTy(), static_cast<double>(node.const_val));
    b.CreateStore(val, out_ptr);
    b.CreateRetVoid();
    return fn;
}

static llvm::Function* emit_relu_kernel(llvm::Module& mod,
                                        llvm::LLVMContext& ctx,
                                        const Node& node) {
    llvm::Function* fn = create_kernel_fn(
        mod, ctx, "k_relu_" + std::to_string(node.id), 2);
    llvm::Value* out_ptr = fn->getArg(0);
    llvm::Value* in_ptr = fn->getArg(1);
    out_ptr->setName("out");
    in_ptr->setName("in");

    const int64_t numel = shape_numel(node.shape);
    emit_loop_or_scalar(fn, ctx, numel, [&](llvm::IRBuilder<>& b, llvm::Value* idx) {
        llvm::Type* f32_ty = b.getFloatTy();
        llvm::Value* src = idx ? b.CreateInBoundsGEP(f32_ty, in_ptr, idx, "in.ptr") : in_ptr;
        llvm::Value* dst = idx ? b.CreateInBoundsGEP(f32_ty, out_ptr, idx, "out.ptr") : out_ptr;
        llvm::Value* x = b.CreateLoad(f32_ty, src, "x");
        llvm::Value* zero = llvm::ConstantFP::get(f32_ty, 0.0);
        llvm::Value* gt0 = b.CreateFCmpOGT(x, zero, "gt0");
        llvm::Value* res = b.CreateSelect(gt0, x, zero, "relu");
        b.CreateStore(res, dst);
    });
    return fn;
}

static llvm::Function* emit_binary_kernel(llvm::Module& mod,
                                          llvm::LLVMContext& ctx,
                                          const Node& node,
                                          const Graph& graph) {
    const int lhs_id = node.inputs[0];
    const int rhs_id = node.inputs[1];
    const bool same_input = (lhs_id == rhs_id);
    const bool lhs_scalar = graph.nodes[static_cast<std::size_t>(lhs_id)].shape.empty();
    const bool rhs_scalar = graph.nodes[static_cast<std::size_t>(rhs_id)].shape.empty();

    std::string prefix = "k_";
    switch (node.kind) {
        case OpKind::Add: prefix += "add_"; break;
        case OpKind::Sub: prefix += "sub_"; break;
        case OpKind::Mul: prefix += "mul_"; break;
        default:
            throw std::runtime_error("internal error: unsupported binary op in emit_binary_kernel");
    }

    llvm::Function* fn = create_kernel_fn(
        mod, ctx, prefix + std::to_string(node.id), same_input ? 2u : 3u);
    llvm::Value* out_ptr = fn->getArg(0);
    llvm::Value* lhs_ptr = fn->getArg(1);
    llvm::Value* rhs_ptr = same_input ? lhs_ptr : fn->getArg(2);
    out_ptr->setName("out");
    lhs_ptr->setName("lhs");
    if (!same_input) {
        rhs_ptr->setName("rhs");
    }

    const int64_t numel = shape_numel(node.shape);
    emit_loop_or_scalar(fn, ctx, numel, [&](llvm::IRBuilder<>& b, llvm::Value* idx) {
        llvm::Type* f32_ty = b.getFloatTy();
        llvm::Value* a_ptr = (idx && !lhs_scalar)
            ? b.CreateInBoundsGEP(f32_ty, lhs_ptr, idx, "lhs.ptr")
            : lhs_ptr;
        llvm::Value* a = b.CreateLoad(f32_ty, a_ptr, "a");

        llvm::Value* r = a;
        if (!same_input) {
            llvm::Value* r_ptr = (idx && !rhs_scalar)
                ? b.CreateInBoundsGEP(f32_ty, rhs_ptr, idx, "rhs.ptr")
                : rhs_ptr;
            r = b.CreateLoad(f32_ty, r_ptr, "b");
        }

        llvm::Value* res = nullptr;
        switch (node.kind) {
            case OpKind::Add: res = b.CreateFAdd(a, r, "add"); break;
            case OpKind::Sub: res = b.CreateFSub(a, r, "sub"); break;
            case OpKind::Mul: res = b.CreateFMul(a, r, "mul"); break;
            default:
                throw std::runtime_error("internal error: unsupported binary op");
        }

        llvm::Value* dst = idx ? b.CreateInBoundsGEP(f32_ty, out_ptr, idx, "out.ptr") : out_ptr;
        b.CreateStore(res, dst);
    });
    return fn;
}

static llvm::Function* emit_matmul_kernel(llvm::Module& mod,
                                          llvm::LLVMContext& ctx,
                                          const Node& node,
                                          const Graph& graph) {
    const int lhs_id = node.inputs[0];
    const int rhs_id = node.inputs[1];
    const bool same_input = (lhs_id == rhs_id);
    const auto& lhs_shape = graph.nodes[static_cast<std::size_t>(lhs_id)].shape;
    const auto& rhs_shape = graph.nodes[static_cast<std::size_t>(rhs_id)].shape;
    const int64_t M = lhs_shape[0];
    const int64_t K = lhs_shape[1];
    const bool is_matvec = (rhs_shape.size() == 1);

    llvm::Function* fn = create_kernel_fn(
        mod, ctx, "k_matmul_" + std::to_string(node.id), same_input ? 2u : 3u);
    llvm::Value* out_ptr = fn->getArg(0);
    llvm::Value* lhs_ptr = fn->getArg(1);
    llvm::Value* rhs_ptr = same_input ? lhs_ptr : fn->getArg(2);
    out_ptr->setName("out");
    lhs_ptr->setName("lhs");
    if (!same_input) {
        rhs_ptr->setName("rhs");
    }

    llvm::IRBuilder<> b(ctx);
    llvm::Type* i64_ty = b.getInt64Ty();
    llvm::Type* f32_ty = b.getFloatTy();
    llvm::Value* zero_f = llvm::ConstantFP::get(f32_ty, 0.0);
    llvm::Value* m_val = b.getInt64(M);
    llvm::Value* k_val = b.getInt64(K);

    auto* entry_bb = llvm::BasicBlock::Create(ctx, "entry", fn);
    auto* i_header_bb = llvm::BasicBlock::Create(ctx, "i.header", fn);
    auto* i_body_bb = llvm::BasicBlock::Create(ctx, "i.body", fn);

    if (is_matvec) {
        auto* k_header_bb = llvm::BasicBlock::Create(ctx, "k.header", fn);
        auto* k_body_bb = llvm::BasicBlock::Create(ctx, "k.body", fn);
        auto* i_latch_bb = llvm::BasicBlock::Create(ctx, "i.latch", fn);
        auto* exit_bb = llvm::BasicBlock::Create(ctx, "exit", fn);

        b.SetInsertPoint(entry_bb);
        b.CreateBr(i_header_bb);

        b.SetInsertPoint(i_header_bb);
        auto* i_phi = b.CreatePHI(i64_ty, 2, "i");
        i_phi->addIncoming(b.getInt64(0), entry_bb);
        b.CreateCondBr(b.CreateICmpSLT(i_phi, m_val, "i.cond"), i_body_bb, exit_bb);

        b.SetInsertPoint(i_body_bb);
        llvm::Value* a_row = b.CreateMul(i_phi, k_val, "a.row", true, true);
        b.CreateBr(k_header_bb);

        b.SetInsertPoint(k_header_bb);
        auto* k_phi = b.CreatePHI(i64_ty, 2, "k");
        auto* acc_phi = b.CreatePHI(f32_ty, 2, "acc");
        k_phi->addIncoming(b.getInt64(0), i_body_bb);
        acc_phi->addIncoming(zero_f, i_body_bb);
        b.CreateCondBr(b.CreateICmpSLT(k_phi, k_val, "k.cond"), k_body_bb, i_latch_bb);

        b.SetInsertPoint(k_body_bb);
        llvm::Value* a_idx = b.CreateAdd(a_row, k_phi, "a.idx", true, true);
        llvm::Value* a_ptr = b.CreateInBoundsGEP(f32_ty, lhs_ptr, a_idx, "a.ptr");
        llvm::Value* a = b.CreateLoad(f32_ty, a_ptr, "a");
        llvm::Value* b_ptr = b.CreateInBoundsGEP(f32_ty, rhs_ptr, k_phi, "b.ptr");
        llvm::Value* bv = b.CreateLoad(f32_ty, b_ptr, "b");
        llvm::Value* prod = b.CreateFMul(a, bv, "prod");
        llvm::Value* acc_next = b.CreateFAdd(acc_phi, prod, "acc.next");
        llvm::Value* k_next = b.CreateAdd(k_phi, b.getInt64(1), "k.next", true, true);
        k_phi->addIncoming(k_next, k_body_bb);
        acc_phi->addIncoming(acc_next, k_body_bb);
        b.CreateBr(k_header_bb);

        b.SetInsertPoint(i_latch_bb);
        llvm::Value* c_ptr = b.CreateInBoundsGEP(f32_ty, out_ptr, i_phi, "c.ptr");
        b.CreateStore(acc_phi, c_ptr);
        llvm::Value* i_next = b.CreateAdd(i_phi, b.getInt64(1), "i.next", true, true);
        i_phi->addIncoming(i_next, i_latch_bb);
        b.CreateBr(i_header_bb);

        b.SetInsertPoint(exit_bb);
        b.CreateRetVoid();
    } else {
        const int64_t N = rhs_shape[1];
        llvm::Value* n_val = b.getInt64(N);

        auto* j_header_bb = llvm::BasicBlock::Create(ctx, "j.header", fn);
        auto* j_body_bb = llvm::BasicBlock::Create(ctx, "j.body", fn);
        auto* k_header_bb = llvm::BasicBlock::Create(ctx, "k.header", fn);
        auto* k_body_bb = llvm::BasicBlock::Create(ctx, "k.body", fn);
        auto* j_latch_bb = llvm::BasicBlock::Create(ctx, "j.latch", fn);
        auto* i_latch_bb = llvm::BasicBlock::Create(ctx, "i.latch", fn);
        auto* exit_bb = llvm::BasicBlock::Create(ctx, "exit", fn);

        b.SetInsertPoint(entry_bb);
        b.CreateBr(i_header_bb);

        b.SetInsertPoint(i_header_bb);
        auto* i_phi = b.CreatePHI(i64_ty, 2, "i");
        i_phi->addIncoming(b.getInt64(0), entry_bb);
        b.CreateCondBr(b.CreateICmpSLT(i_phi, m_val, "i.cond"), i_body_bb, exit_bb);

        b.SetInsertPoint(i_body_bb);
        llvm::Value* a_row = b.CreateMul(i_phi, k_val, "a.row", true, true);
        llvm::Value* c_row = b.CreateMul(i_phi, n_val, "c.row", true, true);
        b.CreateBr(j_header_bb);

        b.SetInsertPoint(j_header_bb);
        auto* j_phi = b.CreatePHI(i64_ty, 2, "j");
        j_phi->addIncoming(b.getInt64(0), i_body_bb);
        b.CreateCondBr(b.CreateICmpSLT(j_phi, n_val, "j.cond"), j_body_bb, i_latch_bb);

        b.SetInsertPoint(j_body_bb);
        b.CreateBr(k_header_bb);

        b.SetInsertPoint(k_header_bb);
        auto* k_phi = b.CreatePHI(i64_ty, 2, "k");
        auto* acc_phi = b.CreatePHI(f32_ty, 2, "acc");
        k_phi->addIncoming(b.getInt64(0), j_body_bb);
        acc_phi->addIncoming(zero_f, j_body_bb);
        b.CreateCondBr(b.CreateICmpSLT(k_phi, k_val, "k.cond"), k_body_bb, j_latch_bb);

        b.SetInsertPoint(k_body_bb);
        llvm::Value* a_idx = b.CreateAdd(a_row, k_phi, "a.idx", true, true);
        llvm::Value* a_ptr = b.CreateInBoundsGEP(f32_ty, lhs_ptr, a_idx, "a.ptr");
        llvm::Value* a = b.CreateLoad(f32_ty, a_ptr, "a");
        llvm::Value* b_row = b.CreateMul(k_phi, n_val, "b.row", true, true);
        llvm::Value* b_idx = b.CreateAdd(b_row, j_phi, "b.idx", true, true);
        llvm::Value* b_ptr = b.CreateInBoundsGEP(f32_ty, rhs_ptr, b_idx, "b.ptr");
        llvm::Value* bv = b.CreateLoad(f32_ty, b_ptr, "b");
        llvm::Value* prod = b.CreateFMul(a, bv, "prod");
        llvm::Value* acc_next = b.CreateFAdd(acc_phi, prod, "acc.next");
        llvm::Value* k_next = b.CreateAdd(k_phi, b.getInt64(1), "k.next", true, true);
        k_phi->addIncoming(k_next, k_body_bb);
        acc_phi->addIncoming(acc_next, k_body_bb);
        b.CreateBr(k_header_bb);

        b.SetInsertPoint(j_latch_bb);
        llvm::Value* c_idx = b.CreateAdd(c_row, j_phi, "c.idx", true, true);
        llvm::Value* c_ptr = b.CreateInBoundsGEP(f32_ty, out_ptr, c_idx, "c.ptr");
        b.CreateStore(acc_phi, c_ptr);
        llvm::Value* j_next = b.CreateAdd(j_phi, b.getInt64(1), "j.next", true, true);
        j_phi->addIncoming(j_next, j_latch_bb);
        b.CreateBr(j_header_bb);

        b.SetInsertPoint(i_latch_bb);
        llvm::Value* i_next = b.CreateAdd(i_phi, b.getInt64(1), "i.next", true, true);
        i_phi->addIncoming(i_next, i_latch_bb);
        b.CreateBr(i_header_bb);

        b.SetInsertPoint(exit_bb);
        b.CreateRetVoid();
    }

    return fn;
}

// --- Fused emitter (default path) ---

static void emit_fused_epilogue(llvm::IRBuilder<>& b,
                                llvm::Value* idx,
                                const FusionGroup& group,
                                const Graph& graph,
                                const std::unordered_map<int, llvm::Value*>& ext_ptr,
                                std::unordered_map<int, llvm::Value*>& ssa_vals,
                                llvm::Value* out_ptr) {
    llvm::Type* f32_ty = b.getFloatTy();
    std::unordered_map<int, llvm::Value*> loaded_ext;

    auto resolve = [&](int op_id) -> llvm::Value* {
        auto ssa_it = ssa_vals.find(op_id);
        if (ssa_it != ssa_vals.end()) {
            return ssa_it->second;
        }
        const Node& op_node = graph.nodes[static_cast<std::size_t>(op_id)];
        if (op_node.kind == OpKind::Const) {
            return llvm::ConstantFP::get(f32_ty, static_cast<double>(op_node.const_val));
        }
        auto ext_it = loaded_ext.find(op_id);
        if (ext_it != loaded_ext.end()) {
            return ext_it->second;
        }
        llvm::Value* base = ext_ptr.at(op_id);
        const bool is_scalar = op_node.shape.empty();
        llvm::Value* ptr = (idx && !is_scalar)
            ? b.CreateInBoundsGEP(f32_ty, base, idx, "ext" + std::to_string(op_id) + ".ptr")
            : base;
        llvm::Value* val = b.CreateLoad(f32_ty, ptr, "v" + std::to_string(op_id));
        loaded_ext[op_id] = val;
        return val;
    };

    for (int id : group.member_ids) {
        if (id == group.matmul_id) continue;
        const Node& node = graph.nodes[static_cast<std::size_t>(id)];
        llvm::Value* res = nullptr;
        switch (node.kind) {
            case OpKind::Const:
                res = llvm::ConstantFP::get(f32_ty, static_cast<double>(node.const_val));
                break;
            case OpKind::Relu: {
                llvm::Value* x = resolve(node.inputs[0]);
                llvm::Value* zero = llvm::ConstantFP::get(f32_ty, 0.0);
                llvm::Value* gt0 = b.CreateFCmpOGT(x, zero, "gt0");
                res = b.CreateSelect(gt0, x, zero, "relu");
                break;
            }
            case OpKind::Add:
            case OpKind::Sub:
            case OpKind::Mul: {
                llvm::Value* a = resolve(node.inputs[0]);
                llvm::Value* r = (node.inputs[1] == node.inputs[0])
                    ? a
                    : resolve(node.inputs[1]);
                if (node.kind == OpKind::Add) {
                    res = b.CreateFAdd(a, r, "add");
                } else if (node.kind == OpKind::Sub) {
                    res = b.CreateFSub(a, r, "sub");
                } else {
                    res = b.CreateFMul(a, r, "mul");
                }
                break;
            }
            default:
                throw std::runtime_error("internal error: unexpected op in fused epilogue");
        }
        ssa_vals[id] = res;
    }

    llvm::Value* dst = idx ? b.CreateInBoundsGEP(f32_ty, out_ptr, idx, "out.ptr") : out_ptr;
    b.CreateStore(ssa_vals.at(group.root_id), dst);
}

static llvm::Function* emit_fused_kernel(llvm::Module& mod,
                                         llvm::LLVMContext& ctx,
                                         const FusionGroup& group,
                                         const Graph& graph) {
    const unsigned param_count = 1u + static_cast<unsigned>(group.external_inputs.size());
    llvm::Function* fn = create_kernel_fn(mod, ctx, group.fn_name, param_count);
    llvm::Value* out_ptr = fn->getArg(0);
    out_ptr->setName("out");

    std::unordered_map<int, llvm::Value*> ext_ptr;
    for (std::size_t i = 0; i < group.external_inputs.size(); ++i) {
        const int id = group.external_inputs[i];
        llvm::Value* arg = fn->getArg(static_cast<unsigned>(i + 1));
        arg->setName("ext" + std::to_string(id));
        ext_ptr[id] = arg;
    }

    if (group.matmul_id == -1) {
        const int64_t numel = shape_numel(group.shape);
        emit_loop_or_scalar(fn, ctx, numel, [&](llvm::IRBuilder<>& b, llvm::Value* idx) {
            std::unordered_map<int, llvm::Value*> ssa_vals;
            emit_fused_epilogue(b, idx, group, graph, ext_ptr, ssa_vals, out_ptr);
        });
        return fn;
    }

    const Node& mm = graph.nodes[static_cast<std::size_t>(group.matmul_id)];
    const int lhs_id = mm.inputs[0];
    const int rhs_id = mm.inputs[1];
    llvm::Value* lhs_ptr = ext_ptr.at(lhs_id);
    llvm::Value* rhs_ptr = ext_ptr.at(rhs_id);
    const auto& lhs_shape = graph.nodes[static_cast<std::size_t>(lhs_id)].shape;
    const auto& rhs_shape = graph.nodes[static_cast<std::size_t>(rhs_id)].shape;
    const int64_t M = lhs_shape[0];
    const int64_t K = lhs_shape[1];
    const bool is_matvec = (rhs_shape.size() == 1);

    llvm::IRBuilder<> b(ctx);
    llvm::Type* i64_ty = b.getInt64Ty();
    llvm::Type* f32_ty = b.getFloatTy();
    llvm::Value* zero_f = llvm::ConstantFP::get(f32_ty, 0.0);
    llvm::Value* m_val = b.getInt64(M);
    llvm::Value* k_val = b.getInt64(K);

    auto* entry_bb = llvm::BasicBlock::Create(ctx, "entry", fn);
    auto* i_header_bb = llvm::BasicBlock::Create(ctx, "i.header", fn);
    auto* i_body_bb = llvm::BasicBlock::Create(ctx, "i.body", fn);

    if (is_matvec) {
        auto* k_header_bb = llvm::BasicBlock::Create(ctx, "k.header", fn);
        auto* k_body_bb = llvm::BasicBlock::Create(ctx, "k.body", fn);
        auto* i_latch_bb = llvm::BasicBlock::Create(ctx, "i.latch", fn);
        auto* exit_bb = llvm::BasicBlock::Create(ctx, "exit", fn);

        b.SetInsertPoint(entry_bb);
        b.CreateBr(i_header_bb);

        b.SetInsertPoint(i_header_bb);
        auto* i_phi = b.CreatePHI(i64_ty, 2, "i");
        i_phi->addIncoming(b.getInt64(0), entry_bb);
        b.CreateCondBr(b.CreateICmpSLT(i_phi, m_val, "i.cond"), i_body_bb, exit_bb);

        b.SetInsertPoint(i_body_bb);
        llvm::Value* a_row = b.CreateMul(i_phi, k_val, "a.row", true, true);
        b.CreateBr(k_header_bb);

        b.SetInsertPoint(k_header_bb);
        auto* k_phi = b.CreatePHI(i64_ty, 2, "k");
        auto* acc_phi = b.CreatePHI(f32_ty, 2, "acc");
        k_phi->addIncoming(b.getInt64(0), i_body_bb);
        acc_phi->addIncoming(zero_f, i_body_bb);
        b.CreateCondBr(b.CreateICmpSLT(k_phi, k_val, "k.cond"), k_body_bb, i_latch_bb);

        b.SetInsertPoint(k_body_bb);
        llvm::Value* a_idx = b.CreateAdd(a_row, k_phi, "a.idx", true, true);
        llvm::Value* a_ptr = b.CreateInBoundsGEP(f32_ty, lhs_ptr, a_idx, "a.ptr");
        llvm::Value* a = b.CreateLoad(f32_ty, a_ptr, "a");
        llvm::Value* b_ptr = b.CreateInBoundsGEP(f32_ty, rhs_ptr, k_phi, "b.ptr");
        llvm::Value* bv = b.CreateLoad(f32_ty, b_ptr, "b");
        llvm::Value* prod = b.CreateFMul(a, bv, "prod");
        llvm::Value* acc_next = b.CreateFAdd(acc_phi, prod, "acc.next");
        llvm::Value* k_next = b.CreateAdd(k_phi, b.getInt64(1), "k.next", true, true);
        k_phi->addIncoming(k_next, k_body_bb);
        acc_phi->addIncoming(acc_next, k_body_bb);
        b.CreateBr(k_header_bb);

        b.SetInsertPoint(i_latch_bb);
        std::unordered_map<int, llvm::Value*> ssa_vals;
        ssa_vals[group.matmul_id] = acc_phi;
        emit_fused_epilogue(b, i_phi, group, graph, ext_ptr, ssa_vals, out_ptr);
        llvm::Value* i_next = b.CreateAdd(i_phi, b.getInt64(1), "i.next", true, true);
        i_phi->addIncoming(i_next, i_latch_bb);
        b.CreateBr(i_header_bb);

        b.SetInsertPoint(exit_bb);
        b.CreateRetVoid();
    } else {
        const int64_t N = rhs_shape[1];
        llvm::Value* n_val = b.getInt64(N);

        auto* j_header_bb = llvm::BasicBlock::Create(ctx, "j.header", fn);
        auto* j_body_bb = llvm::BasicBlock::Create(ctx, "j.body", fn);
        auto* k_header_bb = llvm::BasicBlock::Create(ctx, "k.header", fn);
        auto* k_body_bb = llvm::BasicBlock::Create(ctx, "k.body", fn);
        auto* j_latch_bb = llvm::BasicBlock::Create(ctx, "j.latch", fn);
        auto* i_latch_bb = llvm::BasicBlock::Create(ctx, "i.latch", fn);
        auto* exit_bb = llvm::BasicBlock::Create(ctx, "exit", fn);

        b.SetInsertPoint(entry_bb);
        b.CreateBr(i_header_bb);

        b.SetInsertPoint(i_header_bb);
        auto* i_phi = b.CreatePHI(i64_ty, 2, "i");
        i_phi->addIncoming(b.getInt64(0), entry_bb);
        b.CreateCondBr(b.CreateICmpSLT(i_phi, m_val, "i.cond"), i_body_bb, exit_bb);

        b.SetInsertPoint(i_body_bb);
        llvm::Value* a_row = b.CreateMul(i_phi, k_val, "a.row", true, true);
        llvm::Value* c_row = b.CreateMul(i_phi, n_val, "c.row", true, true);
        b.CreateBr(j_header_bb);

        b.SetInsertPoint(j_header_bb);
        auto* j_phi = b.CreatePHI(i64_ty, 2, "j");
        j_phi->addIncoming(b.getInt64(0), i_body_bb);
        b.CreateCondBr(b.CreateICmpSLT(j_phi, n_val, "j.cond"), j_body_bb, i_latch_bb);

        b.SetInsertPoint(j_body_bb);
        b.CreateBr(k_header_bb);

        b.SetInsertPoint(k_header_bb);
        auto* k_phi = b.CreatePHI(i64_ty, 2, "k");
        auto* acc_phi = b.CreatePHI(f32_ty, 2, "acc");
        k_phi->addIncoming(b.getInt64(0), j_body_bb);
        acc_phi->addIncoming(zero_f, j_body_bb);
        b.CreateCondBr(b.CreateICmpSLT(k_phi, k_val, "k.cond"), k_body_bb, j_latch_bb);

        b.SetInsertPoint(k_body_bb);
        llvm::Value* a_idx = b.CreateAdd(a_row, k_phi, "a.idx", true, true);
        llvm::Value* a_ptr = b.CreateInBoundsGEP(f32_ty, lhs_ptr, a_idx, "a.ptr");
        llvm::Value* a = b.CreateLoad(f32_ty, a_ptr, "a");
        llvm::Value* b_row = b.CreateMul(k_phi, n_val, "b.row", true, true);
        llvm::Value* b_idx = b.CreateAdd(b_row, j_phi, "b.idx", true, true);
        llvm::Value* b_ptr = b.CreateInBoundsGEP(f32_ty, rhs_ptr, b_idx, "b.ptr");
        llvm::Value* bv = b.CreateLoad(f32_ty, b_ptr, "b");
        llvm::Value* prod = b.CreateFMul(a, bv, "prod");
        llvm::Value* acc_next = b.CreateFAdd(acc_phi, prod, "acc.next");
        llvm::Value* k_next = b.CreateAdd(k_phi, b.getInt64(1), "k.next", true, true);
        k_phi->addIncoming(k_next, k_body_bb);
        acc_phi->addIncoming(acc_next, k_body_bb);
        b.CreateBr(k_header_bb);

        b.SetInsertPoint(j_latch_bb);
        llvm::Value* c_idx = b.CreateAdd(c_row, j_phi, "c.idx", true, true);
        std::unordered_map<int, llvm::Value*> ssa_vals;
        ssa_vals[group.matmul_id] = acc_phi;
        emit_fused_epilogue(b, c_idx, group, graph, ext_ptr, ssa_vals, out_ptr);
        llvm::Value* j_next = b.CreateAdd(j_phi, b.getInt64(1), "j.next", true, true);
        j_phi->addIncoming(j_next, j_latch_bb);
        b.CreateBr(j_header_bb);

        b.SetInsertPoint(i_latch_bb);
        llvm::Value* i_next = b.CreateAdd(i_phi, b.getInt64(1), "i.next", true, true);
        i_phi->addIncoming(i_next, i_latch_bb);
        b.CreateBr(i_header_bb);

        b.SetInsertPoint(exit_bb);
        b.CreateRetVoid();
    }

    return fn;
}

JitEngine::JitEngine(const Graph& graph, bool optimize, bool fuse)
    : impl_(std::make_unique<Impl>()) {
    init_native_target_once();

    auto jtmb_exp = llvm::orc::JITTargetMachineBuilder::detectHost();
    if (!jtmb_exp) {
        throw std::runtime_error("failed to detect host target: " +
                                 llvm::toString(jtmb_exp.takeError()));
    }
    auto jtmb = std::move(*jtmb_exp);
    jtmb.setCodeGenOptLevel(optimize ? llvm::CodeGenOptLevel::Default
                                     : llvm::CodeGenOptLevel::None);

    auto tm_exp = jtmb.createTargetMachine();
    if (!tm_exp) {
        throw std::runtime_error("failed to create TargetMachine: " +
                                 llvm::toString(tm_exp.takeError()));
    }
    std::unique_ptr<llvm::TargetMachine> tm = std::move(*tm_exp);

    auto jit_exp = llvm::orc::LLJITBuilder()
                       .setJITTargetMachineBuilder(std::move(jtmb))
                       .create();
    if (!jit_exp) {
        throw std::runtime_error("failed to create LLJIT: " +
                                 llvm::toString(jit_exp.takeError()));
    }
    impl_->jit = std::move(*jit_exp);
    impl_->node_count = graph.nodes.size();

    auto ctx = std::make_unique<llvm::LLVMContext>();
    auto mod = std::make_unique<llvm::Module>("tensorc", *ctx);
    mod->setDataLayout(tm->createDataLayout());
    mod->setTargetTriple(tm->getTargetTriple().str());

    // Emit entry point: void @run(ptr %buffers)
    llvm::Type* ptr_ty = llvm::PointerType::getUnqual(*ctx);
    auto* run_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(*ctx), {ptr_ty}, false);
    auto* run_fn = llvm::Function::Create(
        run_ty, llvm::Function::ExternalLinkage, "run", mod.get());
    llvm::Value* buffers_arg = run_fn->getArg(0);
    buffers_arg->setName("buffers");

    llvm::IRBuilder<> b(*ctx);
    auto* entry = llvm::BasicBlock::Create(*ctx, "entry", run_fn);
    b.SetInsertPoint(entry);

    std::vector<llvm::Value*> slot_ptrs(graph.nodes.size(), nullptr);
    auto get_buf = [&](int id) -> llvm::Value* {
        auto idx = static_cast<std::size_t>(id);
        if (!slot_ptrs[idx]) {
            llvm::Value* slot = b.CreateInBoundsGEP(
                ptr_ty, buffers_arg, b.getInt64(id), "slot" + std::to_string(id));
            slot_ptrs[idx] = b.CreateLoad(
                ptr_ty, slot, "buf" + std::to_string(id));
        }
        return slot_ptrs[idx];
    };

    if (fuse) {
        auto plan = build_fusion_plan(graph);
        for (const auto& group : plan) {
            llvm::Function* kfn = emit_fused_kernel(*mod, *ctx, group, graph);
            std::vector<llvm::Value*> args;
            args.push_back(get_buf(group.root_id));
            for (int ext_id : group.external_inputs) {
                args.push_back(get_buf(ext_id));
            }
            b.CreateCall(kfn, args);
        }
    } else {
        std::vector<llvm::Function*> kernels(graph.nodes.size(), nullptr);
        for (const auto& node : graph.nodes) {
            auto idx = static_cast<std::size_t>(node.id);
            switch (node.kind) {
                case OpKind::Input:
                    break;
                case OpKind::Const:
                    kernels[idx] = emit_const_kernel(*mod, *ctx, node);
                    break;
                case OpKind::Add:
                case OpKind::Sub:
                case OpKind::Mul:
                    kernels[idx] = emit_binary_kernel(*mod, *ctx, node, graph);
                    break;
                case OpKind::Relu:
                    kernels[idx] = emit_relu_kernel(*mod, *ctx, node);
                    break;
                case OpKind::MatMul:
                    kernels[idx] = emit_matmul_kernel(*mod, *ctx, node, graph);
                    break;
            }
        }
        for (const auto& node : graph.nodes) {
            if (node.kind == OpKind::Input) continue;
            llvm::Function* kfn = kernels[static_cast<std::size_t>(node.id)];
            std::vector<llvm::Value*> args;
            args.push_back(get_buf(node.id));
            if (node.kind == OpKind::Relu) {
                args.push_back(get_buf(node.inputs[0]));
            } else if (node.kind == OpKind::Add || node.kind == OpKind::Sub ||
                       node.kind == OpKind::Mul || node.kind == OpKind::MatMul) {
                const int lhs_id = node.inputs[0];
                const int rhs_id = node.inputs[1];
                args.push_back(get_buf(lhs_id));
                if (rhs_id != lhs_id) {
                    args.push_back(get_buf(rhs_id));
                }
            }
            b.CreateCall(kfn, args);
        }
    }
    b.CreateRetVoid();

    verify_module_or_throw(*mod, "before optimization");

    if (optimize) {
        optimize_module(*mod, tm.get());
        verify_module_or_throw(*mod, "after optimization");
    }

    {
        llvm::raw_string_ostream os(impl_->ir_text);
        mod->print(os, nullptr);
    }

    if (auto err = impl_->jit->addIRModule(
            llvm::orc::ThreadSafeModule(std::move(mod), std::move(ctx)))) {
        throw std::runtime_error("failed to add IR module to LLJIT: " +
                                 llvm::toString(std::move(err)));
    }

    auto sym_exp = impl_->jit->lookup("run");
    if (!sym_exp) {
        throw std::runtime_error("failed to look up 'run': " +
                                 llvm::toString(sym_exp.takeError()));
    }
    impl_->run_fn = sym_exp->toPtr<RunFn>();
}

JitEngine::~JitEngine() = default;
JitEngine::JitEngine(JitEngine&&) noexcept = default;
JitEngine& JitEngine::operator=(JitEngine&&) noexcept = default;

const std::string& JitEngine::ir() const {
    return impl_->ir_text;
}

void JitEngine::run(std::vector<std::vector<float>>& buffers) const {
    if (buffers.size() != impl_->node_count) {
        throw std::runtime_error("buffer count does not match compiled graph");
    }
    std::vector<float*> ptrs(buffers.size());
    for (std::size_t i = 0; i < buffers.size(); ++i) {
        ptrs[i] = buffers[i].data();
    }
    impl_->run_fn(ptrs.data());
}

} // namespace tensorc