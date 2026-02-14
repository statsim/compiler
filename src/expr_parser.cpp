#include "types.h"
#include "lexer.h"
#include <cstdlib>

namespace statsim {

// Forward declarations
static ExprPtr parse_or(Cursor& c);
static ExprPtr parse_and(Cursor& c);
static ExprPtr parse_cmp(Cursor& c);
static ExprPtr parse_add(Cursor& c);
static ExprPtr parse_mul(Cursor& c);
static ExprPtr parse_unary(Cursor& c);
static ExprPtr parse_power(Cursor& c);
static ExprPtr parse_postfix(Cursor& c);
static ExprPtr parse_primary(Cursor& c);

// ─── Entry point ───

ExprPtr parse_expr(Cursor& c) {
    return parse_or(c);
}

// ─── Precedence levels ───

static ExprPtr parse_or(Cursor& c) {
    auto lhs = parse_and(c);
    while (c.match(Tok::OrOr)) {
        auto rhs = parse_and(c);
        lhs = std::make_shared<Expr>(BinOp{"||", lhs, rhs});
    }
    return lhs;
}

static ExprPtr parse_and(Cursor& c) {
    auto lhs = parse_cmp(c);
    while (c.match(Tok::AndAnd)) {
        auto rhs = parse_cmp(c);
        lhs = std::make_shared<Expr>(BinOp{"&&", lhs, rhs});
    }
    return lhs;
}

static ExprPtr parse_cmp(Cursor& c) {
    auto lhs = parse_add(c);
    if (c.at(Tok::Gt) || c.at(Tok::Lt) || c.at(Tok::GtEq) ||
        c.at(Tok::LtEq) || c.at(Tok::EqEq) || c.at(Tok::NotEq)) {
        auto op = c.advance().text;
        auto rhs = parse_add(c);
        lhs = std::make_shared<Expr>(BinOp{op, lhs, rhs});
    }
    return lhs;
}

static ExprPtr parse_add(Cursor& c) {
    auto lhs = parse_mul(c);
    while (c.at(Tok::Plus) || c.at(Tok::Minus)) {
        auto op = c.advance().text;
        auto rhs = parse_mul(c);
        lhs = std::make_shared<Expr>(BinOp{op, lhs, rhs});
    }
    return lhs;
}

static ExprPtr parse_mul(Cursor& c) {
    auto lhs = parse_unary(c);
    while (c.at(Tok::Star) || c.at(Tok::Slash) || c.at(Tok::Percent) || c.at(Tok::At)) {
        auto op = c.advance().text;
        auto rhs = parse_unary(c);
        lhs = std::make_shared<Expr>(BinOp{op, lhs, rhs});
    }
    return lhs;
}

static ExprPtr parse_unary(Cursor& c) {
    if (c.at(Tok::Minus) || c.at(Tok::Bang)) {
        auto op = c.advance().text;
        auto operand = parse_unary(c);
        return std::make_shared<Expr>(UnaryOp{op, operand});
    }
    return parse_power(c);
}

static ExprPtr parse_power(Cursor& c) {
    auto base = parse_postfix(c);
    if (c.match(Tok::Caret)) {
        auto exp = parse_unary(c);  // right-associative
        return std::make_shared<Expr>(BinOp{"^", base, exp});
    }
    return base;
}

static ExprPtr parse_postfix(Cursor& c) {
    auto expr = parse_primary(c);

    while (true) {
        if (c.at(Tok::LBrack)) {
            // Indexing: x[i], x[i,j], x[,j], x[i,]
            c.advance();
            std::vector<ExprPtr> indices;
            // First index (may be empty for x[,j])
            if (c.at(Tok::Comma)) {
                indices.push_back(nullptr);  // empty first index
            } else if (c.at(Tok::RBrack)) {
                // x[] — shouldn't happen but handle gracefully
            } else {
                indices.push_back(parse_expr(c));
            }
            while (c.match(Tok::Comma)) {
                if (c.at(Tok::RBrack)) {
                    indices.push_back(nullptr);  // trailing empty: x[i,]
                } else {
                    indices.push_back(parse_expr(c));
                }
            }
            c.expect(Tok::RBrack);
            expr = std::make_shared<Expr>(Index{expr, indices});
        } else if (c.match(Tok::Apostrophe)) {
            // Transpose: x'
            expr = std::make_shared<Expr>(Transpose{expr});
        } else {
            break;
        }
    }
    return expr;
}

static ExprPtr parse_primary(Cursor& c) {
    const auto& tok = c.peek();

    // Number literal
    if (c.at(Tok::Number)) {
        auto t = c.advance();
        return std::make_shared<Expr>(Lit{std::stod(t.text)});
    }

    // String literal
    if (c.at(Tok::String)) {
        auto t = c.advance();
        // Strip surrounding quotes
        return std::make_shared<Expr>(StrLit{t.text.substr(1, t.text.size() - 2)});
    }

    // Parenthesized expression
    if (c.match(Tok::LParen)) {
        auto expr = parse_expr(c);
        c.expect(Tok::RParen);
        return expr;
    }

    // Array literal [a, b, c]
    if (c.at(Tok::LBrack)) {
        c.advance();
        std::vector<ExprPtr> elems;
        if (!c.at(Tok::RBrack)) {
            elems.push_back(parse_expr(c));
            while (c.match(Tok::Comma)) {
                elems.push_back(parse_expr(c));
            }
        }
        c.expect(Tok::RBrack);
        return std::make_shared<Expr>(Array{elems});
    }

    // Identifier — variable ref, function call, or if()
    if (c.at(Tok::Ident)) {
        auto name = c.advance().text;

        // if(cond, then, else)
        if (name == "if" && c.at(Tok::LParen)) {
            c.advance();
            auto cond = parse_expr(c);
            c.expect(Tok::Comma);
            auto then_val = parse_expr(c);
            c.expect(Tok::Comma);
            auto else_val = parse_expr(c);
            c.expect(Tok::RParen);
            return std::make_shared<Expr>(IfExpr{cond, then_val, else_val});
        }

        // Function call: name(args)
        if (c.at(Tok::LParen)) {
            c.advance();
            std::vector<ExprPtr> args;
            if (!c.at(Tok::RParen)) {
                args.push_back(parse_expr(c));
                while (c.match(Tok::Comma)) {
                    args.push_back(parse_expr(c));
                }
            }
            c.expect(Tok::RParen);
            return std::make_shared<Expr>(Call{name, args});
        }

        // Plain variable reference
        return std::make_shared<Expr>(Ref{name});
    }

    throw ParseError("Unexpected token: " + tok.text, tok.line, tok.col);
}

} // namespace statsim
