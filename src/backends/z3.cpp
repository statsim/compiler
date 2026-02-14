#include "../types.h"
#include <sstream>
#include <map>
#include <set>
#include <vector>

namespace statsim {

// ─── Expression → Z3 Python string ───

static std::string emit_expr(const Expr& e);

static std::string emit_expr(const ExprPtr& e) {
    if (!e) return "None";
    return emit_expr(*e);
}

// Track declared array variable names and their range variables
// so we can emit proper Z3 list indexing
static thread_local std::set<std::string> array_vars;

static std::string emit_expr(const Expr& e) {
    return std::visit([](const auto& node) -> std::string {
        using T = std::decay_t<decltype(node)>;

        if constexpr (std::is_same_v<T, Lit>) {
            std::ostringstream os;
            if (node.value == static_cast<int>(node.value) && node.value >= 0 && node.value < 1e9) {
                os << static_cast<int>(node.value);
            } else {
                os << node.value;
            }
            return os.str();
        }
        else if constexpr (std::is_same_v<T, StrLit>) {
            return "\"" + node.value + "\"";
        }
        else if constexpr (std::is_same_v<T, Ref>) {
            if (node.name == "pi") return "math.pi";
            if (node.name == "e") return "math.e";
            return node.name;
        }
        else if constexpr (std::is_same_v<T, BinOp>) {
            auto l = emit_expr(node.lhs);
            auto r = emit_expr(node.rhs);
            if (node.op == "^") return "(" + l + " ** " + r + ")";
            if (node.op == "@") {
                // Matrix multiply — Z3 doesn't have native matmul
                // Emit as a helper call; the helper is emitted in the preamble
                return "z3_matmul(" + l + ", " + r + ")";
            }
            if (node.op == "&&") return "And(" + l + ", " + r + ")";
            if (node.op == "||") return "Or(" + l + ", " + r + ")";
            return "(" + l + " " + node.op + " " + r + ")";
        }
        else if constexpr (std::is_same_v<T, UnaryOp>) {
            if (node.op == "!") return "Not(" + emit_expr(node.operand) + ")";
            return node.op + emit_expr(node.operand);
        }
        else if constexpr (std::is_same_v<T, Call>) {
            std::string args_str;
            for (size_t i = 0; i < node.args.size(); i++) {
                if (i > 0) args_str += ", ";
                args_str += emit_expr(node.args[i]);
            }

            // Z3 function mapping
            if (node.name == "sum") return "Sum(" + args_str + ")";
            if (node.name == "dot") {
                // dot(a, b) → z3_dot(a, b) — helper emitted in preamble
                return "z3_dot(" + args_str + ")";
            }
            if (node.name == "abs") return "z3_abs(" + args_str + ")";
            if (node.name == "exp") return "z3_exp(" + args_str + ")";
            if (node.name == "log") return "z3_log(" + args_str + ")";
            if (node.name == "sqrt") return "z3_sqrt(" + args_str + ")";
            // Pass through for anything else
            return node.name + "(" + args_str + ")";
        }
        else if constexpr (std::is_same_v<T, Index>) {
            auto target = emit_expr(node.target);
            if (node.indices.size() == 1 && node.indices[0]) {
                // Z3 lists use Python indexing (0-based)
                // .sm is 1-based, so subtract 1
                auto idx = emit_expr(node.indices[0]);
                return target + "[" + idx + " - 1]";
            }
            // Multi-dimensional indexing
            std::string idx;
            for (size_t i = 0; i < node.indices.size(); i++) {
                if (i > 0) idx += "][";
                idx += node.indices[i] ? emit_expr(node.indices[i]) + " - 1" : ":";
            }
            return target + "[" + idx + "]";
        }
        else if constexpr (std::is_same_v<T, Array>) {
            std::string s = "[";
            for (size_t i = 0; i < node.elements.size(); i++) {
                if (i > 0) s += ", ";
                s += emit_expr(node.elements[i]);
            }
            return s + "]";
        }
        else if constexpr (std::is_same_v<T, IfExpr>) {
            return "If(" + emit_expr(node.cond) + ", " +
                   emit_expr(node.then_val) + ", " +
                   emit_expr(node.else_val) + ")";
        }
        else if constexpr (std::is_same_v<T, Transpose>) {
            // For Z3, transpose is a no-op on 1D lists
            // For 2D, would need a helper — but portfolio model doesn't need it
            return emit_expr(node.operand);
        }
        return "# unknown";
    }, static_cast<const ExprNode&>(e));
}

// ─── Check if expression uses matrix multiply (needs helper) ───

static bool uses_matmul(const std::vector<Block>& blocks) {
    for (auto& block : blocks) {
        bool found = false;
        std::visit([&](const auto& b) {
            using T = std::decay_t<decltype(b)>;
            if constexpr (std::is_same_v<T, Det>) {
                auto check = [&](const ExprPtr& e, auto& self) -> void {
                    if (!e) return;
                    if (auto* bin = std::get_if<BinOp>(e.get())) {
                        if (bin->op == "@") found = true;
                        self(bin->lhs, self);
                        self(bin->rhs, self);
                    }
                    else if (auto* call = std::get_if<Call>(e.get())) {
                        for (auto& a : call->args) self(a, self);
                    }
                    else if (auto* un = std::get_if<UnaryOp>(e.get())) {
                        self(un->operand, self);
                    }
                };
                check(b.value, check);
            }
        }, block);
        if (found) return true;
    }
    return false;
}

// ─── Check if expression uses dot product (needs helper) ───

static bool uses_dot(const std::vector<Block>& blocks) {
    for (auto& block : blocks) {
        bool found = false;
        std::visit([&](const auto& b) {
            using T = std::decay_t<decltype(b)>;
            if constexpr (std::is_same_v<T, Constrain>) {
                auto check = [&](const ExprPtr& e, auto& self) -> void {
                    if (!e) return;
                    if (auto* call = std::get_if<Call>(e.get())) {
                        if (call->name == "dot") found = true;
                        for (auto& a : call->args) self(a, self);
                    }
                    else if (auto* bin = std::get_if<BinOp>(e.get())) {
                        self(bin->lhs, self);
                        self(bin->rhs, self);
                    }
                };
                check(b.expr, check);
            }
            else if constexpr (std::is_same_v<T, Det>) {
                auto check = [&](const ExprPtr& e, auto& self) -> void {
                    if (!e) return;
                    if (auto* call = std::get_if<Call>(e.get())) {
                        if (call->name == "dot") found = true;
                        for (auto& a : call->args) self(a, self);
                    }
                    else if (auto* bin = std::get_if<BinOp>(e.get())) {
                        self(bin->lhs, self);
                        self(bin->rhs, self);
                    }
                };
                check(b.value, check);
            }
        }, block);
        if (found) return true;
    }
    return false;
}

// ─── Infer Z3 variable type from distribution ───

static std::string z3_type_for_dist(const DistCall& dist) {
    if (dist.name == "Bernoulli" || dist.name == "Bin" || dist.name == "Poisson" ||
        dist.name == "NegBin" || dist.name == "Categorical" || dist.name == "DiscreteUniform" ||
        dist.name == "Multinomial") {
        return "Int";
    }
    return "Real";
}

// ─── Infer Z3 bounds from distribution ───

struct Z3Bounds {
    std::string lo, hi;  // empty = unbounded
};

static Z3Bounds z3_bounds_for_dist(const DistCall& dist) {
    if (dist.name == "Beta") return {"0", "1"};
    if (dist.name == "HalfN" || dist.name == "HalfCauchy" || dist.name == "Exp" ||
        dist.name == "Gamma" || dist.name == "InvGamma" || dist.name == "LogN")
        return {"0", ""};
    if (dist.name == "Uniform" && dist.args.size() >= 2)
        return {emit_expr(dist.args[0]), emit_expr(dist.args[1])};
    if (dist.name == "Bernoulli") return {"0", "1"};
    if (dist.name == "Bin" && dist.args.size() >= 1)
        return {"0", emit_expr(dist.args[0])};
    if (dist.name == "Poisson") return {"0", ""};
    if (dist.name == "DiscreteUniform" && dist.args.size() >= 2)
        return {emit_expr(dist.args[0]), emit_expr(dist.args[1])};
    return {"", ""};
}

// ─── Compile Block[] → Z3 Python code string ───

std::string compile_z3(const std::vector<Block>& blocks) {
    std::vector<const Sample*> samples;
    std::vector<const Observe*> observes;
    std::vector<const Det*> dets;
    std::vector<const Constrain*> constraints;
    std::vector<const DataDecl*> data_decls;
    std::vector<const Directive*> directives;
    std::vector<const Factor*> factors;
    std::vector<const Declare*> declares;
    std::vector<const FuncDef*> funcdefs;

    for (auto& block : blocks) {
        std::visit([&](const auto& b) {
            using T = std::decay_t<decltype(b)>;
            if constexpr (std::is_same_v<T, Sample>)    samples.push_back(&b);
            else if constexpr (std::is_same_v<T, Observe>)   observes.push_back(&b);
            else if constexpr (std::is_same_v<T, Det>)       dets.push_back(&b);
            else if constexpr (std::is_same_v<T, Constrain>) constraints.push_back(&b);
            else if constexpr (std::is_same_v<T, DataDecl>)  data_decls.push_back(&b);
            else if constexpr (std::is_same_v<T, Directive>) directives.push_back(&b);
            else if constexpr (std::is_same_v<T, Factor>)   factors.push_back(&b);
            else if constexpr (std::is_same_v<T, Declare>)  declares.push_back(&b);
            else if constexpr (std::is_same_v<T, FuncDef>)  funcdefs.push_back(&b);
        }, block);
    }

    // Check for optimization directives
    bool has_minimize = false, has_maximize = false, has_satisfy = false;
    const Directive* optim_directive = nullptr;
    for (auto* d : directives) {
        if (d->kind == "minimize") { has_minimize = true; optim_directive = d; }
        if (d->kind == "maximize") { has_maximize = true; optim_directive = d; }
        if (d->kind == "satisfy") has_satisfy = true;
    }

    bool is_optim = has_minimize || has_maximize || has_satisfy;

    // Z3 only supports optimization/constraint models
    if (!is_optim) {
        return "# ERROR: This model uses probabilistic sampling, which is not supported by Z3.\n"
               "# Z3 is a constraint solver — it handles minimize/maximize/satisfy models.\n"
               "# Use a PPL backend (tfpjs, stan, pymc, numpyro) instead.\n"
               "raise RuntimeError('Z3 backend only supports optimization/constraint models')\n";
    }

    // Also reject models with Sample blocks (probabilistic parameters)
    if (!samples.empty()) {
        return "# ERROR: This model uses probabilistic sampling (~), which is not supported by Z3.\n"
               "# Use declared variables with constraints instead.\n"
               "# Use a PPL backend (tfpjs, stan, pymc, numpyro) for sampling.\n"
               "raise RuntimeError('Z3 backend does not support probabilistic sampling')\n";
    }

    std::ostringstream out;

    // ── Preamble ──
    out << "from z3 import *\n";
    out << "import math\n";
    out << "\n";

    // Emit helper functions if needed
    if (uses_dot(blocks)) {
        out << "def z3_dot(a, b):\n";
        out << "    return Sum([a[i] * b[i] for i in range(len(a))])\n";
        out << "\n";
    }

    if (uses_matmul(blocks)) {
        out << "def z3_matmul(a, b):\n";
        out << "    \"\"\"Matrix-vector or vector-matrix multiply for Z3 lists.\"\"\"\n";
        out << "    if isinstance(a[0], list):  # matrix @ vector\n";
        out << "        return [Sum([a[i][j] * b[j] for j in range(len(b))]) for i in range(len(a))]\n";
        out << "    elif isinstance(b[0], list):  # vector @ matrix\n";
        out << "        cols = len(b[0])\n";
        out << "        return [Sum([a[j] * b[j][i] for j in range(len(a))]) for i in range(cols)]\n";
        out << "    else:  # vector dot vector\n";
        out << "        return Sum([a[i] * b[i] for i in range(len(a))])\n";
        out << "\n";
    }

    // Inline function definitions
    for (auto* fd : funcdefs) {
        out << "def " << fd->name << "(";
        for (size_t i = 0; i < fd->params.size(); i++) {
            if (i > 0) out << ", ";
            out << fd->params[i];
        }
        out << "):\n";
        out << "    return " << emit_expr(fd->body) << "\n";
        out << "\n";
    }

    // ── Data declarations ──
    if (!data_decls.empty()) {
        out << "# --- data (provide externally) ---\n";
        for (auto* d : data_decls) {
            out << "# " << d->name << " = ...\n";
        }
        out << "\n";
    }

    // ── Variable declarations ──
    if (!declares.empty()) {
        out << "# --- variables ---\n";
        for (auto* d : declares) {
            std::string z3_type = "Real";
            if (d->type == "Int") z3_type = "Int";

            if (!d->ranges.empty()) {
                auto& r = d->ranges[0];
                std::string hi = emit_expr(r.hi);
                out << d->name << " = [" << z3_type << "(f'" << d->name << "_{i}') for i in range(" << hi << ")]\n";
                array_vars.insert(d->name);

                // Emit bounds if declared
                // Bounds will be added as constraints below
            } else {
                out << d->name << " = " << z3_type << "('" << d->name << "')\n";
            }
        }
        out << "\n";
    }

    // ── Create optimizer/solver ──
    if (has_minimize || has_maximize) {
        out << "opt = Optimize()\n";
    } else {
        out << "s = Solver()\n";
    }
    std::string solver = (has_minimize || has_maximize) ? "opt" : "s";
    out << "\n";

    // ── Bounds constraints from declarations ──
    for (auto* d : declares) {
        if (d->bound_lo || d->bound_hi) {
            if (!d->ranges.empty()) {
                auto& r = d->ranges[0];
                std::string hi = emit_expr(r.hi);
                out << "for i in range(" << hi << "):\n";
                if (d->bound_lo)
                    out << "    " << solver << ".add(" << d->name << "[i] >= " << emit_expr(d->bound_lo) << ")\n";
                if (d->bound_hi)
                    out << "    " << solver << ".add(" << d->name << "[i] <= " << emit_expr(d->bound_hi) << ")\n";
            } else {
                if (d->bound_lo)
                    out << solver << ".add(" << d->name << " >= " << emit_expr(d->bound_lo) << ")\n";
                if (d->bound_hi)
                    out << solver << ".add(" << d->name << " <= " << emit_expr(d->bound_hi) << ")\n";
            }
        }
    }

    // Sampled variables as Z3 variables with bounds (if any exist despite the check above)
    for (auto* s : samples) {
        auto z3_type = z3_type_for_dist(s->dist);
        auto bounds = z3_bounds_for_dist(s->dist);

        if (!s->ranges.empty()) {
            auto& r = s->ranges[0];
            std::string hi = emit_expr(r.hi);
            out << s->name << " = [" << z3_type << "(f'" << s->name << "_{i}') for i in range(" << hi << ")]\n";
            if (!bounds.lo.empty() || !bounds.hi.empty()) {
                out << "for i in range(" << hi << "):\n";
                if (!bounds.lo.empty())
                    out << "    " << solver << ".add(" << s->name << "[i] >= " << bounds.lo << ")\n";
                if (!bounds.hi.empty())
                    out << "    " << solver << ".add(" << s->name << "[i] <= " << bounds.hi << ")\n";
            }
        } else {
            out << s->name << " = " << z3_type << "('" << s->name << "')\n";
            if (!bounds.lo.empty())
                out << solver << ".add(" << s->name << " >= " << bounds.lo << ")\n";
            if (!bounds.hi.empty())
                out << solver << ".add(" << s->name << " <= " << bounds.hi << ")\n";
        }
    }

    out << "\n";

    // ── Deterministic expressions ──
    if (!dets.empty()) {
        out << "# --- deterministic ---\n";
        for (auto* d : dets) {
            out << d->name << " = " << emit_expr(d->value) << "\n";
        }
        out << "\n";
    }

    // ── Constraints ──
    if (!constraints.empty()) {
        out << "# --- constraints ---\n";
        for (auto* c : constraints) {
            out << solver << ".add(" << emit_expr(c->expr) << ")\n";
        }
        out << "\n";
    }

    // ── Objective ──
    if (optim_directive) {
        out << "# --- objective ---\n";
        if (has_minimize) {
            out << solver << ".minimize(" << emit_expr(optim_directive->arg) << ")\n";
        } else if (has_maximize) {
            out << solver << ".maximize(" << emit_expr(optim_directive->arg) << ")\n";
        }
        out << "\n";
    }

    // ── Solve and print results ──
    out << "# --- solve ---\n";
    out << "if " << solver << ".check() == sat:\n";
    out << "    m = " << solver << ".model()\n";

    // Print declared variables
    for (auto* d : declares) {
        if (!d->ranges.empty()) {
            auto& r = d->ranges[0];
            std::string hi = emit_expr(r.hi);
            out << "    for i in range(" << hi << "):\n";
            out << "        print(f'" << d->name << "[{i}] =', m.evaluate(" << d->name << "[i]))\n";
        } else {
            out << "    print('" << d->name << " =', m.evaluate(" << d->name << "))\n";
        }
    }

    // Print deterministic results
    for (auto* d : dets) {
        out << "    print('" << d->name << " =', m.evaluate(" << d->name << "))\n";
    }

    out << "else:\n";
    out << "    print('No solution found')\n";

    array_vars.clear();
    return out.str();
}

} // namespace statsim
