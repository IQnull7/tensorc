#include "lexer.hpp"
#include "parser.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

static std::string read_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("failed to open file: " + path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static void print_expr(const tensorc::Expr& expr, int depth) {
    std::string indent(static_cast<std::size_t>(depth * 2), ' ');
    switch (expr.kind) {
        case tensorc::ExprKind::Number:
            std::cout << indent << "Number " << expr.value << "\n";
            break;
        case tensorc::ExprKind::Var:
            std::cout << indent << "Var " << expr.name << "\n";
            break;
        case tensorc::ExprKind::Binary:
            std::cout << indent << tensorc::binop_name(expr.op) << "\n";
            print_expr(*expr.lhs, depth + 1);
            print_expr(*expr.rhs, depth + 1);
            break;
        case tensorc::ExprKind::Relu:
            std::cout << indent << "Relu\n";
            print_expr(*expr.lhs, depth + 1);
            break;
    }
}

static void print_program(const tensorc::Program& prog) {
    std::cout << "Program:\n";
    for (const auto& stmt : prog.stmts) {
        switch (stmt.kind) {
            case tensorc::StmtKind::Input:
                std::cout << "  Input " << stmt.name << " [";
                for (std::size_t i = 0; i < stmt.dims.size(); ++i) {
                    if (i > 0) std::cout << ", ";
                    std::cout << stmt.dims[i];
                }
                std::cout << "]\n";
                break;
            case tensorc::StmtKind::Assign:
                std::cout << "  Assign " << stmt.name << " =\n";
                print_expr(*stmt.expr, 2);
                break;
            case tensorc::StmtKind::Output:
                std::cout << "  Output " << stmt.name << "\n";
                break;
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: tensorc <program.tc>\n";
        return 1;
    }
    try {
        std::string source = read_file(argv[1]);
        tensorc::Lexer lexer(source);
        auto tokens = lexer.tokenize();
        tensorc::Parser parser(std::move(tokens));
        auto program = parser.parse_program();
        print_program(program);
    } catch (const tensorc::CompileError& e) {
        std::cerr << argv[1] << ":" << e.line << ":" << e.col
                  << ": error: " << e.what() << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}