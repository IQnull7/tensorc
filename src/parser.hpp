#pragma once

#include "ast.hpp"
#include "lexer.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tensorc {

class Parser {
public:
    explicit Parser(std::vector<Token> tokens);
    Program parse_program();

private:
    const Token& peek() const;
    bool check(TokenKind kind) const;
    Token advance();
    bool match(TokenKind kind);
    Token expect(TokenKind kind, const std::string& what);
    void skip_newlines();

    Stmt parse_stmt();
    Stmt parse_input();
    Stmt parse_output();
    Stmt parse_assign();
    int64_t parse_dim();

    std::unique_ptr<Expr> parse_expr();
    std::unique_ptr<Expr> parse_term();
    std::unique_ptr<Expr> parse_primary();

    std::vector<Token> tokens_;
    std::size_t pos_ = 0;
};

} // namespace tensorc