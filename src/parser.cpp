#include "parser.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <utility>

namespace tensorc {

static std::string describe_token(const Token& tok) {
    if (tok.kind == TokenKind::Newline) return "end of line";
    if (tok.kind == TokenKind::Eof) return "end of file";
    return "'" + tok.text + "'";
}

static float parse_float(const Token& tok, bool negate) {
    errno = 0;
    char* end = nullptr;
    double val = std::strtod(tok.text.c_str(), &end);
    if (end == tok.text.c_str() || *end != '\0') {
        throw CompileError(tok.line, tok.col,
                           "invalid number literal '" + tok.text + "'");
    }
    if (errno == ERANGE && val != 0.0) {
        throw CompileError(tok.line, tok.col,
                           "number literal out of range '" + tok.text + "'");
    }
    if (negate) val = -val;
    float f = static_cast<float>(val);
    if (!std::isfinite(f)) {
        throw CompileError(tok.line, tok.col,
                           "number literal overflows float32 '" + tok.text + "'");
    }
    return f;
}

Parser::Parser(std::vector<Token> tokens) : tokens_(std::move(tokens)) {}

const Token& Parser::peek() const {
    if (pos_ >= tokens_.size()) return tokens_.back();
    return tokens_[pos_];
}

bool Parser::check(TokenKind kind) const {
    return peek().kind == kind;
}

Token Parser::advance() {
    Token tok = peek();
    if (pos_ + 1 < tokens_.size()) {
        pos_++;
    }
    return tok;
}

bool Parser::match(TokenKind kind) {
    if (!check(kind)) return false;
    advance();
    return true;
}

Token Parser::expect(TokenKind kind, const std::string& what) {
    if (!check(kind)) {
        const Token& tok = peek();
        throw CompileError(tok.line, tok.col,
                           "expected " + what + ", got " + describe_token(tok));
    }
    return advance();
}

void Parser::skip_newlines() {
    while (check(TokenKind::Newline)) {
        advance();
    }
}

Program Parser::parse_program() {
    Program prog;
    skip_newlines();
    while (!check(TokenKind::Eof)) {
        prog.stmts.push_back(parse_stmt());
        if (check(TokenKind::Newline)) {
            skip_newlines();
        } else if (!check(TokenKind::Eof)) {
            const Token& tok = peek();
            throw CompileError(tok.line, tok.col,
                               "expected end of line after statement, got " +
                                   describe_token(tok));
        }
    }
    return prog;
}

Stmt Parser::parse_stmt() {
    if (check(TokenKind::KwInput)) return parse_input();
    if (check(TokenKind::KwOutput)) return parse_output();
    if (check(TokenKind::Ident)) return parse_assign();
    const Token& tok = peek();
    throw CompileError(tok.line, tok.col,
                       "expected statement (input, output, or assignment), got " +
                           describe_token(tok));
}

int64_t Parser::parse_dim() {
    Token tok = expect(TokenKind::Number, "positive integer dimension");
    for (char c : tok.text) {
        if (c < '0' || c > '9') {
            throw CompileError(tok.line, tok.col,
                               "dimension must be a positive integer, got '" +
                                   tok.text + "'");
        }
    }
    errno = 0;
    char* end = nullptr;
    long long val = std::strtoll(tok.text.c_str(), &end, 10);
    if (errno == ERANGE || end == tok.text.c_str() || *end != '\0' || val <= 0) {
        throw CompileError(tok.line, tok.col,
                           "dimension must be a positive integer, got '" +
                               tok.text + "'");
    }
    return static_cast<int64_t>(val);
}

Stmt Parser::parse_input() {
    Token kw = expect(TokenKind::KwInput, "input");
    Token name = expect(TokenKind::Ident, "tensor name");
    expect(TokenKind::LBracket, "'['");

    std::vector<int64_t> dims;
    dims.push_back(parse_dim());
    if (match(TokenKind::Comma)) {
        dims.push_back(parse_dim());
        if (check(TokenKind::Comma)) {
            const Token& tok = peek();
            throw CompileError(tok.line, tok.col,
                               "only 1D and 2D tensors are supported");
        }
    }
    expect(TokenKind::RBracket, "']'");

    Stmt s;
    s.kind = StmtKind::Input;
    s.line = kw.line;
    s.col = kw.col;
    s.name = name.text;
    s.dims = std::move(dims);
    return s;
}

Stmt Parser::parse_output() {
    Token kw = expect(TokenKind::KwOutput, "output");
    Token name = expect(TokenKind::Ident, "tensor name");

    Stmt s;
    s.kind = StmtKind::Output;
    s.line = kw.line;
    s.col = kw.col;
    s.name = name.text;
    return s;
}

Stmt Parser::parse_assign() {
    Token name = expect(TokenKind::Ident, "tensor name");
    expect(TokenKind::Equal, "'='");
    auto expr = parse_expr();

    Stmt s;
    s.kind = StmtKind::Assign;
    s.line = name.line;
    s.col = name.col;
    s.name = name.text;
    s.expr = std::move(expr);
    return s;
}

std::unique_ptr<Expr> Parser::parse_expr() {
    auto left = parse_term();
    while (check(TokenKind::Plus) || check(TokenKind::Minus)) {
        Token op_tok = advance();
        BinOp op = (op_tok.kind == TokenKind::Plus) ? BinOp::Add : BinOp::Sub;
        auto right = parse_term();

        auto node = std::make_unique<Expr>();
        node->kind = ExprKind::Binary;
        node->line = op_tok.line;
        node->col = op_tok.col;
        node->op = op;
        node->lhs = std::move(left);
        node->rhs = std::move(right);
        left = std::move(node);
    }
    return left;
}

std::unique_ptr<Expr> Parser::parse_term() {
    auto left = parse_primary();
    while (check(TokenKind::Star) || check(TokenKind::At)) {
        Token op_tok = advance();
        BinOp op = (op_tok.kind == TokenKind::Star) ? BinOp::Mul : BinOp::MatMul;
        auto right = parse_primary();

        auto node = std::make_unique<Expr>();
        node->kind = ExprKind::Binary;
        node->line = op_tok.line;
        node->col = op_tok.col;
        node->op = op;
        node->lhs = std::move(left);
        node->rhs = std::move(right);
        left = std::move(node);
    }
    return left;
}

std::unique_ptr<Expr> Parser::parse_primary() {
    if (check(TokenKind::Number)) {
        Token tok = advance();
        auto node = std::make_unique<Expr>();
        node->kind = ExprKind::Number;
        node->line = tok.line;
        node->col = tok.col;
        node->value = parse_float(tok, false);
        return node;
    }

    if (check(TokenKind::Minus)) {
        Token minus_tok = advance();
        if (!check(TokenKind::Number)) {
            throw CompileError(minus_tok.line, minus_tok.col,
                               "unary '-' is only supported on numeric literals "
                               "(write '0 - expr' to negate an expression)");
        }
        Token num_tok = advance();
        auto node = std::make_unique<Expr>();
        node->kind = ExprKind::Number;
        node->line = minus_tok.line;
        node->col = minus_tok.col;
        node->value = parse_float(num_tok, true);
        return node;
    }

    if (check(TokenKind::Ident)) {
        Token tok = advance();
        auto node = std::make_unique<Expr>();
        node->kind = ExprKind::Var;
        node->line = tok.line;
        node->col = tok.col;
        node->name = tok.text;
        return node;
    }

    if (check(TokenKind::KwRelu)) {
        Token kw = advance();
        expect(TokenKind::LParen, "'('");
        auto arg = parse_expr();
        expect(TokenKind::RParen, "')'");

        auto node = std::make_unique<Expr>();
        node->kind = ExprKind::Relu;
        node->line = kw.line;
        node->col = kw.col;
        node->lhs = std::move(arg);
        return node;
    }

    if (check(TokenKind::LParen)) {
        advance();
        auto inner = parse_expr();
        expect(TokenKind::RParen, "')'");
        return inner;
    }

    const Token& tok = peek();
    throw CompileError(tok.line, tok.col,
                       "expected expression, got " + describe_token(tok));
}

} // namespace tensorc