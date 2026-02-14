#pragma once

#include <string>
#include <vector>
#include <stdexcept>

namespace statsim {

enum class Tok {
    // Literals
    Number, Ident, String,
    // Operators
    Plus, Minus, Star, Slash, Caret, Percent, At, Apostrophe,
    Gt, Lt, GtEq, LtEq, EqEq, NotEq, AndAnd, OrOr, Bang,
    // Punctuation
    LParen, RParen, LBrack, RBrack, Comma, Colon, Pipe, Eq, Tilde,
    // Structure
    Newline, Eof,
};

struct Token {
    Tok kind;
    std::string text;
    int line;
    int col;
};

class Lexer {
public:
    explicit Lexer(const std::string& source);
    const std::vector<Token>& tokens() const { return tokens_; }

private:
    void tokenize(const std::string& source);
    void push(Tok kind, const std::string& text, int line, int col);
    std::vector<Token> tokens_;
};

class ParseError : public std::runtime_error {
public:
    int line, col;
    ParseError(const std::string& msg, int line, int col)
        : std::runtime_error(msg), line(line), col(col) {}
};

// Shared cursor used by both parser.cpp and expr_parser.cpp
struct Cursor {
    const std::vector<Token>* tokens;
    size_t pos = 0;

    const Token& peek() const;
    const Token& advance();
    bool at(Tok kind) const;
    bool match(Tok kind);
    const Token& expect(Tok kind);
    bool at_end() const;
    bool at_line_end() const;  // at Newline or Eof
};

// expr_parser.cpp
ExprPtr parse_expr(Cursor& c);

} // namespace statsim
