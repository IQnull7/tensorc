#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace tensorc {

struct CompileError : std::runtime_error {
    int line;
    int col;
    CompileError(int line, int col, const std::string& msg)
        : std::runtime_error(msg), line(line), col(col) {}
};

enum class TokenKind {
    KwInput,
    KwOutput,
    KwRelu,
    Ident,
    Number,
    LBracket,
    RBracket,
    LParen,
    RParen,
    Comma,
    Equal,
    Plus,
    Minus,
    Star,
    At,
    Newline,
    Eof,
};

struct Token {
    TokenKind kind;
    std::string text;
    int line;
    int col;
};

const char* token_kind_name(TokenKind kind);

class Lexer {
public:
    explicit Lexer(std::string source);
    std::vector<Token> tokenize();

private:
    char peek() const;
    char advance();
    void skip_spaces_and_comments();
    Token scan_ident_or_keyword(int start_line, int start_col);
    Token scan_number(int start_line, int start_col);

    std::string src_;
    std::size_t pos_ = 0;
    int line_ = 1;
    int col_ = 1;
};

} // namespace tensorc