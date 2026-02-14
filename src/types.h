#pragma once

#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace statsim {

// ─── Expression AST ───

struct Expr;
using ExprPtr = std::shared_ptr<Expr>;

struct Lit      { double value; };
struct StrLit   { std::string value; };
struct Ref      { std::string name; };
struct BinOp    { std::string op; ExprPtr lhs, rhs; };
struct UnaryOp  { std::string op; ExprPtr operand; };
struct Call      { std::string name; std::vector<ExprPtr> args; };
struct Index     { ExprPtr target; std::vector<ExprPtr> indices; };  // nullptr = empty slice
struct Array     { std::vector<ExprPtr> elements; };
struct IfExpr    { ExprPtr cond, then_val, else_val; };
struct Transpose { ExprPtr operand; };

using ExprNode = std::variant<
    Lit, StrLit, Ref, BinOp, UnaryOp, Call,
    Index, Array, IfExpr, Transpose>;

struct Expr : ExprNode {
    using ExprNode::variant;
};

// ─── Range (for plates) ───

struct Range {
    std::string var;
    ExprPtr lo, hi;
    ExprPtr filter;  // optional: e.g. i<j
};

// ─── Distribution call ───

struct DistCall {
    std::string name;            // e.g. "Beta", "N", "MvN"
    std::vector<ExprPtr> args;
};

// ─── Suffixes ───

struct Truncation { ExprPtr lo, hi; };  // nullptr = unbounded side
struct Censoring  { ExprPtr lo, hi; };

// ─── Block types (9 line types) ───

struct Sample {
    std::string name;
    DistCall dist;
    std::vector<Range> ranges;
    std::optional<Truncation> trunc;
};

struct Observe {
    std::string name;
    DistCall dist;
    ExprPtr observed;
    std::vector<Range> ranges;
    std::optional<Truncation> trunc;
};

struct Det {
    std::string name;
    ExprPtr value;
};

struct Constrain {
    ExprPtr expr;  // boolean expression
};

struct Declare {
    std::string name;
    std::string type;           // "Real", "Int", "Simplex", etc.
    ExprPtr bound_lo, bound_hi; // optional bounds
    std::vector<ExprPtr> dims;
    std::vector<Range> ranges;
};

struct FuncDef {
    std::string name;
    std::vector<std::string> params;
    ExprPtr body;
};

struct SubmodelDef {
    std::string name;
    std::vector<std::string> params;
    std::vector<std::variant<struct Sample, struct Observe, struct Det, struct Constrain>> body;
};

struct Factor {
    ExprPtr expr;
};

struct DataDecl {
    std::string name;
};

struct Directive {
    std::string kind;           // "sample", "minimize", "maximize", "satisfy"
    ExprPtr arg;                // nullptr for "satisfy"
};

// ─── Block = one parsed line ───

using Block = std::variant<
    Sample, Observe, Det, Constrain, Declare, FuncDef,
    SubmodelDef, Factor, DataDecl, Directive>;

// ─── Compile options ───

struct CompileOptions {
    std::string target;     // "tfpjs", "pymc", "stan", "z3"
    std::string mode;       // "script" (default) or "module"
};

struct CompileResult {
    std::string code;
    std::vector<std::string> data_names;
    std::vector<std::string> param_names;
    std::string inference_mode;  // "sample", "optimize", "satisfy", ""
};

// ─── Public API ───

std::vector<Block> parse(const std::string& source);
std::vector<Block> expand(const std::vector<Block>& blocks);
std::string compile(const std::vector<Block>& blocks, const std::string& target);
CompileResult compile(const std::vector<Block>& blocks, const CompileOptions& opts);

} // namespace statsim
