#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdio>
using namespace llvm;

int main() {
    InitializeNativeTarget();
    InitializeNativeTargetAsmPrinter();

    auto ctx = std::make_unique<LLVMContext>();
    auto mod = std::make_unique<Module>("smoke", *ctx);
    IRBuilder<> b(*ctx);

    // float kernel(float x, float y) { return x*x + y; }
    auto *f32 = b.getFloatTy();
    auto *fty = FunctionType::get(f32, {f32, f32}, false);
    auto *fn = Function::Create(fty, Function::ExternalLinkage, "kernel", mod.get());
    b.SetInsertPoint(BasicBlock::Create(*ctx, "entry", fn));
    auto *sq = b.CreateFMul(fn->getArg(0), fn->getArg(0));
    b.CreateRet(b.CreateFAdd(sq, fn->getArg(1)));

    if (verifyModule(*mod, &errs())) return 1;
    mod->print(outs(), nullptr);
    outs().flush();

    ExitOnError check;
    auto jit = check(orc::LLJITBuilder().create());
    check(jit->addIRModule(orc::ThreadSafeModule(std::move(mod), std::move(ctx))));
    auto addr = check(jit->lookup("kernel"));
    auto *kernel = addr.toPtr<float (*)(float, float)>();
    std::printf("result = %.1f\n", kernel(3.0f, 1.0f));
}