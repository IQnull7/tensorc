#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tensorc {

enum class BinOp {
    Add,
    Sub,
    Mul,
    MatMul,
};

inline const char* binop_name(BinOp op) {
    switch (op) {
        case BinOp::Add:    return "Add";
        case BinOp::Sub:    return "Sub";
        case BinOp::Mul:    return "Mul";
        case BinOp::MatMul: return "MatMul";
    }
    return "Unknown";
}

enum class ExprKind {
    Number,
    Var,
    Binary,
    Relu,
};

struct Expr {
    ExprKind kind = ExprKind::Number;
    int line = 0;
    int col = 0;

    // For Number
    float value = 0.0f;

    // For Var
    std::string name;

    // For Binary (uses op, lhs, rhs) and Relu (uses lhs)
    BinOp op = BinOp::Add;
    std::unique_ptr<Expr> lhs;
    std::unique_ptr<Expr> rhs;
};

enum class StmtKind {
    Input,
    Assign,
    Output,
};

struct Stmt {
    StmtKind kind = StmtKind::Input;
    int line = 0;
    int col = 0;
    std::string name;
    std::vector<int64_t> dims;   // For Input
    std::unique_ptr<Expr> expr;  // For Assign
};

struct Program {
    std::vector<Stmt> stmts;
};

} // namespace tensorc