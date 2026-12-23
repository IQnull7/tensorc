#include "lexer.hpp"

#include <cctype>
#include <utility>

namespace tensorc {

const char* token_kind_name(TokenKind kind) {
    switch (kind) {
        case TokenKind::KwInput:  return "KwInput";
        case TokenKind::KwOutput: return "KwOutput";
        case TokenKind::KwRelu:   return "KwRelu";
        case TokenKind::Ident:    return "Ident";
        case TokenKind::Number:   return "Number";
        case TokenKind::LBracket: return "LBracket";
        case TokenKind::RBracket: return "RBracket";
        case TokenKind::LParen:   return "LParen";
        case TokenKind::RParen:   return "RParen";
        case TokenKind::Comma:    return "Comma";
        case TokenKind::Equal:    return "Equal";
        case TokenKind::Plus:     return "Plus";
        case TokenKind::Minus:    return "Minus";
        case TokenKind::Star:     return "Star";
        case TokenKind::At:       return "At";
        case TokenKind::Newline:  return "Newline";
        case TokenKind::Eof:      return "Eof";
    }
    return "Unknown";
}

static bool is_ident_start(char c) {
    auto uc = static_cast<unsigned char>(c);
    return std::isalpha(uc) || c == '_';
}

static bool is_ident_char(char c) {
    auto uc = static_cast<unsigned char>(c);
    return std::isalnum(uc) || c == '_';
}

static bool is_digit(char c) {
    return std::isdigit(static_cast<unsigned char>(c)) != 0;
}

Lexer::Lexer(std::string source) : src_(std::move(source)) {}

char Lexer::peek() const {
    if (pos_ >= src_.size()) return '\0';
    return src_[pos_];
}

char Lexer::advance() {
    char c = src_[pos_++];
    if (c == '\n') {
        line_++;
        col_ = 1;
    } else {
        col_++;
    }
    return c;
}

void Lexer::skip_spaces_and_comments() {
    while (pos_ < src_.size()) {
        char c = peek();
        if (c == ' ' || c == '\t' || c == '\r') {
            advance();
        } else if (c == '#') {
            while (pos_ < src_.size() && peek() != '\n') {
                advance();
            }
        } else {
            break;
        }
    }
}

Token Lexer::scan_ident_or_keyword(int start_line, int start_col) {
    std::size_t start = pos_;
    while (pos_ < src_.size() && is_ident_char(peek())) {
        advance();
    }
    std::string text = src_.substr(start, pos_ - start);
    TokenKind kind = TokenKind::Ident;
    if (text == "input") kind = TokenKind::KwInput;
    else if (text == "output") kind = TokenKind::KwOutput;
    else if (text == "relu") kind = TokenKind::KwRelu;
    return Token{kind, text, start_line, start_col};
}

Token Lexer::scan_number(int start_line, int start_col) {
    std::size_t start = pos_;
    while (pos_ < src_.size() && is_digit(peek())) {
        advance();
    }
    if (pos_ < src_.size() && peek() == '.') {
        advance();
        if (pos_ >= src_.size() || !is_digit(peek())) {
            throw CompileError(start_line, start_col,
                               "malformed number: expected digit after '.'");
        }
        while (pos_ < src_.size() && is_digit(peek())) {
            advance();
        }
    }
    if (pos_ < src_.size() && (peek() == 'e' || peek() == 'E')) {
        advance();
        if (pos_ < src_.size() && (peek() == '+' || peek() == '-')) {
            advance();
        }
        if (pos_ >= src_.size() || !is_digit(peek())) {
            throw CompileError(start_line, start_col,
                               "malformed number: expected digit in exponent");
        }
        while (pos_ < src_.size() && is_digit(peek())) {
            advance();
        }
    }
    if (pos_ < src_.size() && peek() == '.') {
        throw CompileError(line_, col_, "malformed number: unexpected '.'");
    }
    if (pos_ < src_.size() && is_ident_start(peek())) {
        throw CompileError(line_, col_,
                           std::string("malformed number: unexpected '") + peek() + "'");
    }
    return Token{TokenKind::Number, src_.substr(start, pos_ - start), start_line, start_col};
}

std::vector<Token> Lexer::tokenize() {
    std::vector<Token> tokens;
    while (true) {
        skip_spaces_and_comments();
        if (pos_ >= src_.size()) {
            tokens.push_back(Token{TokenKind::Eof, "", line_, col_});
            break;
        }
        int start_line = line_;
        int start_col = col_;
        char c = peek();

        if (c == '\n') {
            advance();
            tokens.push_back(Token{TokenKind::Newline, "\\n", start_line, start_col});
        } else if (is_ident_start(c)) {
            tokens.push_back(scan_ident_or_keyword(start_line, start_col));
        } else if (is_digit(c)) {
            tokens.push_back(scan_number(start_line, start_col));
        } else {
            advance();
            TokenKind kind;
            switch (c) {
                case '[': kind = TokenKind::LBracket; break;
                case ']': kind = TokenKind::RBracket; break;
                case '(': kind = TokenKind::LParen;   break;
                case ')': kind = TokenKind::RParen;   break;
                case ',': kind = TokenKind::Comma;    break;
                case '=': kind = TokenKind::Equal;    break;
                case '+': kind = TokenKind::Plus;     break;
                case '-': kind = TokenKind::Minus;    break;
                case '*': kind = TokenKind::Star;     break;
                case '@': kind = TokenKind::At;       break;
                default:
                    throw CompileError(start_line, start_col,
                                       std::string("unexpected character '") + c + "'");
            }
            tokens.push_back(Token{kind, std::string(1, c), start_line, start_col});
        }
    }
    return tokens;
}

} 