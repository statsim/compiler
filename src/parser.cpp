#include "types.h"
#include "lexer.h"
#include <cctype>
#include <sstream>

namespace statsim {

// ═══════════════════════════════════════════
//  Lexer implementation
// ═══════════════════════════════════════════

void Lexer::push(Tok kind, const std::string& text, int line, int col) {
    tokens_.push_back({kind, text, line, col});
}

Lexer::Lexer(const std::string& src) { tokenize(src); }

void Lexer::tokenize(const std::string& src) {
    int line = 1, col = 1;
    size_t i = 0;
    auto at = [&](size_t off = 0) -> char {
        return (i + off < src.size()) ? src[i + off] : '\0';
    };
    auto skip = [&](int n = 1) { for (int k = 0; k < n; k++) { if (at() == '\n') { line++; col = 1; } else { col++; } i++; } };

    while (i < src.size()) {
        // Skip whitespace (not newlines)
        if (at() == ' ' || at() == '\t') { skip(); continue; }

        // Comment: # to end of line
        if (at() == '#') {
            while (i < src.size() && at() != '\n') skip();
            continue;
        }

        // Newline
        if (at() == '\n') {
            // Collapse multiple newlines into one
            if (tokens_.empty() || tokens_.back().kind != Tok::Newline) {
                push(Tok::Newline, "\\n", line, col);
            }
            skip();
            continue;
        }

        int tok_line = line, tok_col = col;

        // Number: digits, optional dot, optional exponent
        if (std::isdigit(at()) || (at() == '.' && std::isdigit(at(1)))) {
            size_t start = i;
            while (std::isdigit(at())) skip();
            if (at() == '.' && std::isdigit(at(1))) { skip(); while (std::isdigit(at())) skip(); }
            if (at() == 'e' || at() == 'E') {
                skip();
                if (at() == '+' || at() == '-') skip();
                while (std::isdigit(at())) skip();
            }
            push(Tok::Number, src.substr(start, i - start), tok_line, tok_col);
            continue;
        }

        // String literal
        if (at() == '"') {
            size_t start = i;
            skip();  // opening "
            while (i < src.size() && at() != '"' && at() != '\n') {
                if (at() == '\\') skip();  // escape
                skip();
            }
            if (at() == '"') skip();  // closing "
            push(Tok::String, src.substr(start, i - start), tok_line, tok_col);
            continue;
        }

        // Identifier or keyword
        if (std::isalpha(at()) || at() == '_') {
            size_t start = i;
            while (std::isalnum(at()) || at() == '_') skip();
            push(Tok::Ident, src.substr(start, i - start), tok_line, tok_col);
            continue;
        }

        // Two-character operators
        if (at() == '>' && at(1) == '=') { push(Tok::GtEq, ">=", tok_line, tok_col); skip(2); continue; }
        if (at() == '<' && at(1) == '=') { push(Tok::LtEq, "<=", tok_line, tok_col); skip(2); continue; }
        if (at() == '=' && at(1) == '=') { push(Tok::EqEq, "==", tok_line, tok_col); skip(2); continue; }
        if (at() == '!' && at(1) == '=') { push(Tok::NotEq, "!=", tok_line, tok_col); skip(2); continue; }
        if (at() == '&' && at(1) == '&') { push(Tok::AndAnd, "&&", tok_line, tok_col); skip(2); continue; }
        if (at() == '|' && at(1) == '|') { push(Tok::OrOr, "||", tok_line, tok_col); skip(2); continue; }

        // Single-character tokens
        switch (at()) {
            case '+': push(Tok::Plus,       "+", tok_line, tok_col); skip(); continue;
            case '-': push(Tok::Minus,      "-", tok_line, tok_col); skip(); continue;
            case '*': push(Tok::Star,       "*", tok_line, tok_col); skip(); continue;
            case '/': push(Tok::Slash,      "/", tok_line, tok_col); skip(); continue;
            case '^': push(Tok::Caret,      "^", tok_line, tok_col); skip(); continue;
            case '%': push(Tok::Percent,    "%", tok_line, tok_col); skip(); continue;
            case '@': push(Tok::At,         "@", tok_line, tok_col); skip(); continue;
            case '\'': push(Tok::Apostrophe,"'", tok_line, tok_col); skip(); continue;
            case '>': push(Tok::Gt,         ">", tok_line, tok_col); skip(); continue;
            case '<': push(Tok::Lt,         "<", tok_line, tok_col); skip(); continue;
            case '!': push(Tok::Bang,       "!", tok_line, tok_col); skip(); continue;
            case '(': push(Tok::LParen,     "(", tok_line, tok_col); skip(); continue;
            case ')': push(Tok::RParen,     ")", tok_line, tok_col); skip(); continue;
            case '[': push(Tok::LBrack,     "[", tok_line, tok_col); skip(); continue;
            case ']': push(Tok::RBrack,     "]", tok_line, tok_col); skip(); continue;
            case ',': push(Tok::Comma,      ",", tok_line, tok_col); skip(); continue;
            case ':': push(Tok::Colon,      ":", tok_line, tok_col); skip(); continue;
            case '|': push(Tok::Pipe,       "|", tok_line, tok_col); skip(); continue;
            case '=': push(Tok::Eq,         "=", tok_line, tok_col); skip(); continue;
            case '~': push(Tok::Tilde,      "~", tok_line, tok_col); skip(); continue;
        }

        // Unknown character — skip
        skip();
    }

    // Ensure file ends with newline then EOF
    if (!tokens_.empty() && tokens_.back().kind != Tok::Newline) {
        push(Tok::Newline, "\\n", line, col);
    }
    push(Tok::Eof, "", line, col);
}

// ═══════════════════════════════════════════
//  Cursor implementation
// ═══════════════════════════════════════════

static const Token EOF_TOKEN{Tok::Eof, "", 0, 0};

const Token& Cursor::peek() const {
    if (pos < tokens->size()) return (*tokens)[pos];
    return EOF_TOKEN;
}

const Token& Cursor::advance() {
    const auto& tok = peek();
    if (pos < tokens->size()) pos++;
    return tok;
}

bool Cursor::at(Tok kind) const { return peek().kind == kind; }

bool Cursor::match(Tok kind) {
    if (at(kind)) { advance(); return true; }
    return false;
}

const Token& Cursor::expect(Tok kind) {
    if (!at(kind)) {
        const auto& tok = peek();
        throw ParseError("Expected token kind " + std::to_string(static_cast<int>(kind))
                         + ", got '" + tok.text + "'", tok.line, tok.col);
    }
    return advance();
}

bool Cursor::at_end() const { return at(Tok::Eof); }
bool Cursor::at_line_end() const { return at(Tok::Newline) || at(Tok::Eof); }

// ═══════════════════════════════════════════
//  Line-level parser
// ═══════════════════════════════════════════

// Forward declarations for local helpers
static DistCall parse_dist_call(Cursor& c);
static std::vector<Range> parse_suffix_ranges(Cursor& c);
static std::optional<Truncation> parse_truncation(Cursor& c);
static Block parse_line(Cursor& c);

static bool is_upper(const std::string& s) {
    return !s.empty() && std::isupper(s[0]);
}

// Parse distribution call: DistName(arg1, arg2, ...)
static DistCall parse_dist_call(Cursor& c) {
    auto name = c.expect(Tok::Ident).text;
    c.expect(Tok::LParen);
    std::vector<ExprPtr> args;
    if (!c.at(Tok::RParen)) {
        args.push_back(parse_expr(c));
        while (c.match(Tok::Comma)) {
            // Check if this comma starts a suffix range (name = expr : expr)
            // Look ahead: if next is Ident followed by Eq, it's a range suffix, not a dist arg
            if (c.at(Tok::Ident)) {
                size_t save = c.pos;
                auto maybe_name = c.peek().text;
                // Peek two ahead to check for =
                if (c.pos + 1 < c.tokens->size() && (*c.tokens)[c.pos + 1].kind == Tok::Eq) {
                    // This is a range suffix like i=1:N, back up
                    c.pos = save;
                    // The comma was already consumed; we need to "unconsume" it
                    // Actually, we can't unconsume. Let's handle this differently.
                    // We'll break out and let the caller handle suffixes.
                    break;
                }
            }
            args.push_back(parse_expr(c));
        }
    }
    c.expect(Tok::RParen);
    return {name, args};
}

// After the main part of a line, parse optional suffix: , i=1:N, T[lo,hi]
static std::vector<Range> parse_suffix_ranges(Cursor& c) {
    std::vector<Range> ranges;
    while (c.at(Tok::Comma)) {
        // Look ahead to determine if this is a range (name = expr : expr)
        if (c.pos + 2 < c.tokens->size() &&
            (*c.tokens)[c.pos + 1].kind == Tok::Ident &&
            (*c.tokens)[c.pos + 2].kind == Tok::Eq) {
            c.advance();  // consume comma
            Range r;
            r.var = c.expect(Tok::Ident).text;
            c.expect(Tok::Eq);
            r.lo = parse_expr(c);
            c.expect(Tok::Colon);
            r.hi = parse_expr(c);
            // Optional filter: , i<j
            if (c.at(Tok::Comma)) {
                size_t save = c.pos;
                c.advance();
                // Check if next looks like a filter (not a range)
                if (c.at(Tok::Ident) && c.pos + 1 < c.tokens->size() &&
                    (*c.tokens)[c.pos + 1].kind != Tok::Eq) {
                    // Could be a filter like i<j, or another range
                    // For now, only handle filter if it's a comparison
                    auto filter_expr = parse_expr(c);
                    // Check if it's a comparison
                    if (auto* bin = std::get_if<BinOp>(filter_expr.get())) {
                        if (bin->op == "<" || bin->op == ">" || bin->op == "<=" || bin->op == ">=" ||
                            bin->op == "==" || bin->op == "!=") {
                            r.filter = filter_expr;
                        } else {
                            // Not a filter — back up, it might be another range
                            c.pos = save;
                        }
                    } else {
                        c.pos = save;
                    }
                } else {
                    c.pos = save;
                }
            }
            ranges.push_back(r);
        } else {
            break;
        }
    }
    return ranges;
}

static std::optional<Truncation> parse_truncation(Cursor& c) {
    // T[lo, hi] or C[lo, hi] — look for Ident "T" or "C" followed by [
    if (c.at(Tok::Ident) && (c.peek().text == "T" || c.peek().text == "C")) {
        if (c.pos + 1 < c.tokens->size() && (*c.tokens)[c.pos + 1].kind == Tok::LBrack) {
            c.advance();  // T or C
            c.advance();  // [
            ExprPtr lo, hi;
            if (!c.at(Tok::Comma)) {
                lo = parse_expr(c);
            }
            c.expect(Tok::Comma);
            if (!c.at(Tok::RBrack)) {
                hi = parse_expr(c);
            }
            c.expect(Tok::RBrack);
            return Truncation{lo, hi};
        }
    }
    return std::nullopt;
}

// Determine what kind of line this is and parse it
static Block parse_line(Cursor& c) {
    const auto& tok = c.peek();

    // Directive: sample(N), minimize(expr), maximize(expr), satisfy
    if (c.at(Tok::Ident)) {
        auto name = tok.text;
        if (name == "satisfy") {
            c.advance();
            return Directive{"satisfy", nullptr};
        }
        if ((name == "sample" || name == "minimize" || name == "maximize") &&
            c.pos + 1 < c.tokens->size() && (*c.tokens)[c.pos + 1].kind == Tok::LParen) {
            // Could be directive or function call — check if followed by (expr) then line end
            // Directives: sample(N), minimize(expr), maximize(expr)
            c.advance();
            c.expect(Tok::LParen);
            auto arg = parse_expr(c);
            c.expect(Tok::RParen);
            return Directive{name, arg};
        }
        if (name == "factor") {
            c.advance();
            c.expect(Tok::LParen);
            auto arg = parse_expr(c);
            c.expect(Tok::RParen);
            return Factor{arg};
        }
        if (name == "data") {
            c.advance();
            auto varname = c.expect(Tok::Ident).text;
            return DataDecl{varname};
        }
    }

    // Unnamed sample: ~ Dist(...) — output line inside submodel body
    if (c.at(Tok::Tilde)) {
        c.advance();
        auto dist = parse_dist_call(c);
        auto trunc = parse_truncation(c);
        auto ranges = parse_suffix_ranges(c);
        return Sample{"", dist, ranges, trunc};
    }

    // Lines starting with an identifier — need to look ahead
    if (c.at(Tok::Ident)) {
        size_t save = c.pos;
        auto name = c.advance().text;

        // Handle indexed LHS: name[idx] — consume the index (cosmetic, real range in suffix)
        if (c.at(Tok::LBrack)) {
            // Peek ahead to distinguish indexing from other bracket uses
            // If this is name[idx] ~ or name[idx] = or name[idx] :, consume the index
            size_t save_idx = c.pos;
            c.advance();  // [
            // Skip over the index contents to find the closing ]
            int depth = 1;
            while (depth > 0 && !c.at_end()) {
                if (c.at(Tok::LBrack)) depth++;
                else if (c.at(Tok::RBrack)) depth--;
                if (depth > 0) c.advance();
            }
            if (c.at(Tok::RBrack)) c.advance();  // ]

            // Check what follows: ~, =, : indicate this was an indexed LHS
            if (!c.at(Tok::Tilde) && !c.at(Tok::Eq) && !c.at(Tok::Colon)) {
                // Not an indexed LHS — backtrack
                c.pos = save_idx;
            }
            // Otherwise, index consumed, continue with name as the variable name
        }

        // name ~ Dist(...) [| observed]  →  Sample or Observe
        if (c.match(Tok::Tilde)) {
            auto dist = parse_dist_call(c);
            auto trunc = parse_truncation(c);

            // Check for | (observe)
            if (c.match(Tok::Pipe)) {
                auto observed = parse_expr(c);
                auto ranges = parse_suffix_ranges(c);
                return Observe{name, dist, observed, ranges, trunc};
            }

            auto ranges = parse_suffix_ranges(c);
            return Sample{name, dist, ranges, trunc};
        }

        // name(params) = expr  →  FuncDef
        if (c.at(Tok::LParen)) {
            // Could be FuncDef if followed by ) =
            size_t save2 = c.pos;
            c.advance();  // (
            std::vector<std::string> params;
            if (c.at(Tok::Ident)) {
                params.push_back(c.advance().text);
                while (c.match(Tok::Comma)) {
                    params.push_back(c.expect(Tok::Ident).text);
                }
            }
            if (c.match(Tok::RParen) && c.match(Tok::Eq)) {
                auto body = parse_expr(c);
                return FuncDef{name, params, body};
            }
            // Not a FuncDef — backtrack
            c.pos = save;
            name = c.advance().text;
        }

        // name : Type  →  Declaration
        if (c.match(Tok::Colon)) {
            auto type = c.expect(Tok::Ident).text;
            ExprPtr bound_lo, bound_hi;
            std::vector<ExprPtr> dims;
            // Optional bounds: [lo, hi]
            if (c.at(Tok::LBrack)) {
                c.advance();
                if (!c.at(Tok::Comma)) bound_lo = parse_expr(c);
                c.expect(Tok::Comma);
                if (!c.at(Tok::RBrack)) bound_hi = parse_expr(c);
                c.expect(Tok::RBrack);
            }
            auto ranges = parse_suffix_ranges(c);
            return Declare{name, type, bound_lo, bound_hi, dims, ranges};
        }

        // name = expr  →  Deterministic
        if (c.match(Tok::Eq)) {
            auto value = parse_expr(c);
            return Det{name, value};
        }

        // If we get here with a name, backtrack and try as constraint expression
        c.pos = save;
    }

    // Bare expression → Constraint (boolean expression)
    auto expr = parse_expr(c);
    return Constrain{expr};
}

// ═══════════════════════════════════════════
//  Source preprocessing: extract submodel blocks
// ═══════════════════════════════════════════

struct RawSubmodel {
    std::string header;
    std::vector<std::string> body_lines;
};

static bool is_submodel_header(const std::string& line) {
    // Must start at column 0 with uppercase, contain '(', end with ':'
    if (line.empty() || !std::isupper(static_cast<unsigned char>(line[0]))) return false;
    auto paren = line.find('(');
    if (paren == std::string::npos) return false;
    auto last = line.find_last_not_of(" \t\r");
    return last != std::string::npos && line[last] == ':';
}

static std::pair<std::string, std::vector<RawSubmodel>>
split_source_blocks(const std::string& source) {
    std::vector<std::string> lines;
    std::istringstream stream(source);
    std::string line;
    while (std::getline(stream, line)) lines.push_back(line);

    std::string top_level;
    std::vector<RawSubmodel> submodels;

    size_t i = 0;
    while (i < lines.size()) {
        auto& ln = lines[i];

        // Strip comment to check structure, but keep original for non-submodel lines
        std::string trimmed = ln;
        auto comment_pos = trimmed.find('#');
        if (comment_pos != std::string::npos) trimmed = trimmed.substr(0, comment_pos);

        if (is_submodel_header(trimmed)) {
            RawSubmodel sm;
            sm.header = trimmed;
            i++;
            // Collect indented body lines
            while (i < lines.size()) {
                auto& body_ln = lines[i];
                if (body_ln.empty() || body_ln.find_first_not_of(" \t") == std::string::npos) {
                    i++; continue;  // skip blank lines inside body
                }
                size_t indent = body_ln.find_first_not_of(" \t");
                if (indent == 0) break;  // not indented = end of body
                sm.body_lines.push_back(body_ln.substr(indent));
                i++;
            }
            submodels.push_back(std::move(sm));
        } else {
            top_level += ln + "\n";
            i++;
        }
    }
    return {top_level, submodels};
}

static std::pair<std::string, std::vector<std::string>>
parse_submodel_header(const std::string& header) {
    Lexer lexer(header);
    Cursor c{&lexer.tokens(), 0};
    auto name = c.expect(Tok::Ident).text;
    c.expect(Tok::LParen);
    std::vector<std::string> params;
    if (c.at(Tok::Ident)) {
        params.push_back(c.advance().text);
        while (c.match(Tok::Comma))
            params.push_back(c.expect(Tok::Ident).text);
    }
    c.expect(Tok::RParen);
    return {name, params};
}

// ═══════════════════════════════════════════
//  Public API: parse(source) → Block[]
// ═══════════════════════════════════════════

static std::vector<Block> parse_lines(const std::string& source) {
    Lexer lexer(source);
    Cursor c{&lexer.tokens(), 0};
    std::vector<Block> blocks;

    while (c.match(Tok::Newline)) {}

    while (!c.at_end()) {
        blocks.push_back(parse_line(c));
        if (!c.at_end()) {
            if (c.at(Tok::Newline)) {
                while (c.match(Tok::Newline)) {}
            } else {
                const auto& tok = c.peek();
                throw ParseError("Expected newline after statement, got '" + tok.text + "'",
                                tok.line, tok.col);
            }
        }
    }
    return blocks;
}

std::vector<Block> parse(const std::string& source) {
    auto [top_source, raw_submodels] = split_source_blocks(source);

    std::vector<Block> blocks;

    // Parse submodel definitions
    for (auto& rsm : raw_submodels) {
        auto [name, params] = parse_submodel_header(rsm.header);
        SubmodelDef def;
        def.name = name;
        def.params = params;

        for (auto& body_line : rsm.body_lines) {
            auto body_blocks = parse_lines(body_line);
            for (auto& bb : body_blocks) {
                std::visit([&](auto& b) {
                    using T = std::decay_t<decltype(b)>;
                    if constexpr (std::is_same_v<T, Sample> || std::is_same_v<T, Observe> ||
                                  std::is_same_v<T, Det> || std::is_same_v<T, Constrain>) {
                        def.body.push_back(std::move(b));
                    } else {
                        throw ParseError("Invalid statement inside submodel body", 0, 0);
                    }
                }, bb);
            }
        }
        blocks.push_back(std::move(def));
    }

    // Parse top-level source
    auto top_blocks = parse_lines(top_source);
    blocks.insert(blocks.end(), top_blocks.begin(), top_blocks.end());

    return blocks;
}

} // namespace statsim
