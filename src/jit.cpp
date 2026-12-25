#include "jit.hpp"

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
#include "llvm/IR/Type.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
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

    // Deduplicate identical operand pointers so 'noalias' is never violated (e.g., x - x).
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

JitEngine::JitEngine(const Graph& graph) : impl_(std::make_unique<Impl>()) {
    init_native_target_once();

    auto jit_exp = llvm::orc::LLJITBuilder().create();
    if (!jit_exp) {
        throw std::runtime_error("failed to create LLJIT: " +
                                 llvm::toString(jit_exp.takeError()));
    }
    impl_->jit = std::move(*jit_exp);
    impl_->node_count = graph.nodes.size();

    auto ctx = std::make_unique<llvm::LLVMContext>();
    auto mod = std::make_unique<llvm::Module>("tensorc", *ctx);
    mod->setDataLayout(impl_->jit->getDataLayout());
    mod->setTargetTriple(impl_->jit->getTargetTriple().str());

    // Emit one kernel function per computed node in topological order.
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
                throw std::runtime_error(
                    "MatMul LLVM codegen is not implemented yet (coming in M5)");
        }
    }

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

    for (const auto& node : graph.nodes) {
        if (node.kind == OpKind::Input) continue;
        llvm::Function* kfn = kernels[static_cast<std::size_t>(node.id)];
        std::vector<llvm::Value*> args;
        args.push_back(get_buf(node.id));
        if (node.kind == OpKind::Relu) {
            args.push_back(get_buf(node.inputs[0]));
        } else if (node.kind == OpKind::Add || node.kind == OpKind::Sub ||
                   node.kind == OpKind::Mul) {
            const int lhs_id = node.inputs[0];
            const int rhs_id = node.inputs[1];
            args.push_back(get_buf(lhs_id));
            if (rhs_id != lhs_id) {
                args.push_back(get_buf(rhs_id));
            }
        }
        b.CreateCall(kfn, args);
    }
    b.CreateRetVoid();

    std::string verify_err;
    {
        llvm::raw_string_ostream os(verify_err);
        if (llvm::verifyModule(*mod, &os)) {
            os.flush();
            throw std::runtime_error("LLVM IR verification failed:\n" + verify_err);
        }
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