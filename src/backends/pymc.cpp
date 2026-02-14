#include "../types.h"
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace statsim {

// ─── Plate context: strip [plate_var] indexing in vectorized emissions ───

static thread_local std::set<std::string> plate_vars;

// ─── Expression → Python/PyTensor string ───

static std::string emit_expr(const Expr& e);

static std::string emit_expr(const ExprPtr& e) {
    if (!e) return "None";
    return emit_expr(*e);
}

static bool is_integral_value(double x) {
    return x == static_cast<long long>(x);
}

static std::string emit_index_expr_0_based(const ExprPtr& e) {
    return "(" + emit_expr(e) + ") - 1";
}

static std::string emit_expr(const Expr& e) {
    return std::visit([](const auto& node) -> std::string {
        using T = std::decay_t<decltype(node)>;

        if constexpr (std::is_same_v<T, Lit>) {
            std::ostringstream os;
            if (is_integral_value(node.value) && node.value >= 0 && node.value < 1e9) {
                os << static_cast<long long>(node.value);
            } else {
                os << node.value;
            }
            return os.str();
        }
        else if constexpr (std::is_same_v<T, StrLit>) {
            return "\"" + node.value + "\"";
        }
        else if constexpr (std::is_same_v<T, Ref>) {
            if (node.name == "pi") return "np.pi";
            if (node.name == "e") return "np.e";
            if (node.name == "I") return "pt.eye(N)";
            return node.name;
        }
        else if constexpr (std::is_same_v<T, BinOp>) {
            auto l = emit_expr(node.lhs);
            auto r = emit_expr(node.rhs);
            if (node.op == "^")  return "pt.pow(" + l + ", " + r + ")";
            if (node.op == "@")  return "pt.dot(" + l + ", " + r + ")";
            if (node.op == "&&") return "pt.and_(" + l + ", " + r + ")";
            if (node.op == "||") return "pt.or_(" + l + ", " + r + ")";
            return "(" + l + " " + node.op + " " + r + ")";
        }
        else if constexpr (std::is_same_v<T, UnaryOp>) {
            auto o = emit_expr(node.operand);
            if (node.op == "!") return "pt.logical_not(" + o + ")";
            return "(" + node.op + o + ")";
        }
        else if constexpr (std::is_same_v<T, Call>) {
            static const std::map<std::string, std::string> fn_map = {
                {"exp", "pt.exp"}, {"log", "pt.log"}, {"sqrt", "pt.sqrt"}, {"abs", "pt.abs"},
                {"sin", "pt.sin"}, {"cos", "pt.cos"}, {"tan", "pt.tan"},
                {"sum", "pt.sum"}, {"prod", "pt.prod"}, {"mean", "pt.mean"},
                {"diag", "pt.diag"}, {"inv", "pt.linalg.inv"}, {"det", "pt.linalg.det"},
                {"tr", "pt.linalg.trace"}, {"dot", "pt.dot"}, {"softmax", "pm.math.softmax"},
                {"expit", "pm.math.sigmoid"}, {"logit", "pm.math.logit"},
                {"chol", "pt.linalg.cholesky"}, {"var", "pt.var"}, {"sd", "pt.std"},
                {"outer", "pt.outer"}, {"sqdist", "sqdist"},
            };

            std::string args;
            for (size_t i = 0; i < node.args.size(); i++) {
                if (i > 0) args += ", ";
                args += emit_expr(node.args[i]);
            }

            auto it = fn_map.find(node.name);
            if (it != fn_map.end()) return it->second + "(" + args + ")";
            return node.name + "(" + args + ")";
        }
        else if constexpr (std::is_same_v<T, Index>) {
            auto target = emit_expr(node.target);

            // Plate-aware: x[i] where i is plate variable → x (vectorized)
            if (node.indices.size() == 1 && node.indices[0]) {
                if (auto* ref = std::get_if<Ref>(node.indices[0].get())) {
                    if (plate_vars.count(ref->name)) return target;
                }
            }

            std::string idx;
            for (size_t i = 0; i < node.indices.size(); i++) {
                if (i > 0) idx += ", ";
                idx += node.indices[i] ? emit_index_expr_0_based(node.indices[i]) : ":";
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
            return "pt.switch(" + emit_expr(node.cond) + ", " +
                   emit_expr(node.then_val) + ", " +
                   emit_expr(node.else_val) + ")";
        }
        else if constexpr (std::is_same_v<T, Transpose>) {
            return "(" + emit_expr(node.operand) + ").T";
        }
        return "None";
    }, static_cast<const ExprNode&>(e));
}

// ─── Detect when plates require explicit loops ───

static bool expr_needs_loop(const ExprPtr& e, const std::set<std::string>& pvars) {
    if (!e) return false;
    return std::visit([&](const auto& node) -> bool {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, Ref>) {
            // Plain plate var usage outside simple indexing
            return pvars.count(node.name) > 0;
        }
        else if constexpr (std::is_same_v<T, Index>) {
            if (node.indices.size() == 1 && node.indices[0]) {
                // Simple x[i] with i in plate vars is vectorizable
                if (auto* ref = std::get_if<Ref>(node.indices[0].get())) {
                    if (pvars.count(ref->name))
                        return expr_needs_loop(node.target, pvars);
                }
                // Offset x[t-1] requires loop
                if (auto* bin = std::get_if<BinOp>(node.indices[0].get())) {
                    if (auto* ref = std::get_if<Ref>(bin->lhs.get())) {
                        if (pvars.count(ref->name)) return true;
                    }
                }
            }
            if (expr_needs_loop(node.target, pvars)) return true;
            for (auto& idx : node.indices)
                if (expr_needs_loop(idx, pvars)) return true;
            return false;
        }
        else if constexpr (std::is_same_v<T, BinOp>) {
            return expr_needs_loop(node.lhs, pvars) || expr_needs_loop(node.rhs, pvars);
        }
        else if constexpr (std::is_same_v<T, UnaryOp>) {
            return expr_needs_loop(node.operand, pvars);
        }
        else if constexpr (std::is_same_v<T, Call>) {
            for (auto& a : node.args)
                if (expr_needs_loop(a, pvars)) return true;
            return false;
        }
        else if constexpr (std::is_same_v<T, IfExpr>) {
            return expr_needs_loop(node.cond, pvars) ||
                   expr_needs_loop(node.then_val, pvars) ||
                   expr_needs_loop(node.else_val, pvars);
        }
        else if constexpr (std::is_same_v<T, Transpose>) {
            return expr_needs_loop(node.operand, pvars);
        }
        else if constexpr (std::is_same_v<T, Array>) {
            for (auto& el : node.elements)
                if (expr_needs_loop(el, pvars)) return true;
            return false;
        }
        return false;
    }, static_cast<const ExprNode&>(*e));
}

static bool block_needs_loop(const DistCall& dist, const ExprPtr& observed,
                             const std::vector<Range>& ranges) {
    if (ranges.empty()) return false;
    for (const auto& r : ranges) {
        if (r.filter) return true;
    }
    std::set<std::string> pvars;
    for (auto& r : ranges) pvars.insert(r.var);
    for (auto& a : dist.args)
        if (expr_needs_loop(a, pvars)) return true;
    if (observed && expr_needs_loop(observed, pvars)) return true;
    return false;
}

// ─── Distribution mapping ───

struct DistInfo {
    std::string pymc_name;
    std::vector<std::string> param_names;
};

static const std::map<std::string, DistInfo>& dist_map() {
    static const std::map<std::string, DistInfo> m = {
        {"N",               {"Normal",                     {"mu", "sigma"}}},
        {"LogN",            {"LogNormal",                  {"mu", "sigma"}}},
        {"HalfN",           {"HalfNormal",                 {"sigma"}}},
        {"StudentT",        {"StudentT",                   {"nu", "mu", "sigma"}}},
        {"Cauchy",          {"Cauchy",                     {"alpha", "beta"}}},
        {"HalfCauchy",      {"HalfCauchy",                 {"beta"}}},
        {"Exp",             {"Exponential",                {"lam"}}},
        {"Gamma",           {"Gamma",                      {"alpha", "beta"}}},
        {"InvGamma",        {"InverseGamma",               {"alpha", "beta"}}},
        {"Beta",            {"Beta",                       {"alpha", "beta"}}},
        {"Uniform",         {"Uniform",                    {"lower", "upper"}}},
        {"Laplace",         {"Laplace",                    {"mu", "b"}}},
        {"Weibull",         {"Weibull",                    {"alpha", "beta"}}},
        {"VonMises",        {"VonMises",                   {"mu", "kappa"}}},
        {"MvN",             {"MvNormal",                   {"mu", "cov"}}},
        {"LKJ",             {"LKJCorr",                    {"n", "eta"}}},
        {"Wishart",         {"Wishart",                    {"nu", "V"}}},
        {"InvWishart",      {"InverseWishart",             {"nu", "psi"}}},
        {"Dirichlet",       {"Dirichlet",                  {"a"}}},
        {"Bernoulli",       {"Bernoulli",                  {"p"}}},
        {"Bin",             {"Binomial",                   {"n", "p"}}},
        {"Poisson",         {"Poisson",                    {"mu"}}},
        {"NegBin",          {"NegativeBinomial",           {"n", "p"}}},
        {"Categorical",     {"Categorical",                {"p"}}},
        {"DiscreteUniform", {"DiscreteUniform",            {"lower", "upper"}}},
        {"Multinomial",     {"Multinomial",                {"n", "p"}}},
        {"ZIP",             {"ZeroInflatedPoisson",        {"psi", "mu"}}},
        {"ZINB",            {"ZeroInflatedNegativeBinomial", {"psi", "n", "p"}}},
    };
    return m;
}

static std::string emit_dist_args(const std::vector<ExprPtr>& args,
                                  const std::vector<std::string>& param_names) {
    std::string s;
    for (size_t i = 0; i < args.size(); i++) {
        if (i > 0) s += ", ";
        if (i < param_names.size() && !param_names[i].empty()) {
            s += param_names[i] + "=" + emit_expr(args[i]);
        } else {
            s += emit_expr(args[i]);
        }
    }
    return s;
}

static std::string emit_call_as_component_dist(const Call& call) {
    auto it = dist_map().find(call.name);
    if (it == dist_map().end()) {
        std::string args;
        for (size_t i = 0; i < call.args.size(); i++) {
            if (i > 0) args += ", ";
            args += emit_expr(call.args[i]);
        }
        return "pm." + call.name + ".dist(" + args + ")";
    }
    const auto& info = it->second;
    return "pm." + info.pymc_name + ".dist(" + emit_dist_args(call.args, info.param_names) + ")";
}

static std::string emit_single_dist(const DistCall& dist,
                                    const std::string& name_expr,
                                    const ExprPtr& observed,
                                    const std::string& shape_expr,
                                    const std::optional<Truncation>& trunc) {
    // Mix(weights, ComponentDist)
    if (dist.name == "Mix" && dist.args.size() >= 2) {
        std::string comp = "None";
        if (auto* call = std::get_if<Call>(dist.args[1].get())) {
            comp = emit_call_as_component_dist(*call);
        } else {
            comp = emit_expr(dist.args[1]);
        }

        std::string s = "pm.Mixture(" + name_expr + ", w=" + emit_expr(dist.args[0]) +
                        ", comp_dists=" + comp;
        if (observed) s += ", observed=" + emit_expr(observed);
        if (!shape_expr.empty()) s += ", shape=" + shape_expr;
        s += ")";
        return s;
    }

    auto it = dist_map().find(dist.name);
    if (it == dist_map().end()) {
        std::string s = "pm." + dist.name + "(" + name_expr;
        for (auto& a : dist.args) s += ", " + emit_expr(a);
        if (observed) s += ", observed=" + emit_expr(observed);
        if (!shape_expr.empty()) s += ", shape=" + shape_expr;
        s += ")";
        return s;
    }

    const auto& info = it->second;
    std::string kwargs = emit_dist_args(dist.args, info.param_names);

    // Optional truncation wrapper for generic dists
    if (trunc) {
        std::string base = "pm." + info.pymc_name + ".dist(" + kwargs + ")";
        std::string s = "pm.Truncated(" + name_expr + ", " + base;
        if (trunc->lo) s += ", lower=" + emit_expr(trunc->lo);
        if (trunc->hi) s += ", upper=" + emit_expr(trunc->hi);
        if (observed) s += ", observed=" + emit_expr(observed);
        if (!shape_expr.empty()) s += ", shape=" + shape_expr;
        s += ")";
        return s;
    }

    std::string s = "pm." + info.pymc_name + "(" + name_expr;
    if (!kwargs.empty()) s += ", " + kwargs;
    if (observed) s += ", observed=" + emit_expr(observed);
    if (!shape_expr.empty()) s += ", shape=" + shape_expr;
    s += ")";
    return s;
}

static void set_plate_context(const std::vector<Range>& ranges) {
    plate_vars.clear();
    for (auto& r : ranges) plate_vars.insert(r.var);
}

static void clear_plate_context() {
    plate_vars.clear();
}

static std::string range_size_expr(const Range& r) {
    if (auto* lo_lit = std::get_if<Lit>(r.lo.get())) {
        if (lo_lit->value == 1) return emit_expr(r.hi);
    }
    return "(" + emit_expr(r.hi) + " - " + emit_expr(r.lo) + " + 1)";
}

static bool uses_sqdist_expr(const ExprPtr& e) {
    if (!e) return false;
    return std::visit([&](const auto& node) -> bool {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, Call>) {
            if (node.name == "sqdist") return true;
            for (auto& a : node.args) if (uses_sqdist_expr(a)) return true;
            return false;
        }
        else if constexpr (std::is_same_v<T, BinOp>) {
            return uses_sqdist_expr(node.lhs) || uses_sqdist_expr(node.rhs);
        }
        else if constexpr (std::is_same_v<T, UnaryOp>) {
            return uses_sqdist_expr(node.operand);
        }
        else if constexpr (std::is_same_v<T, Index>) {
            if (uses_sqdist_expr(node.target)) return true;
            for (auto& i : node.indices) if (uses_sqdist_expr(i)) return true;
            return false;
        }
        else if constexpr (std::is_same_v<T, IfExpr>) {
            return uses_sqdist_expr(node.cond) || uses_sqdist_expr(node.then_val) ||
                   uses_sqdist_expr(node.else_val);
        }
        else if constexpr (std::is_same_v<T, Transpose>) {
            return uses_sqdist_expr(node.operand);
        }
        else if constexpr (std::is_same_v<T, Array>) {
            for (auto& el : node.elements) if (uses_sqdist_expr(el)) return true;
            return false;
        }
        return false;
    }, static_cast<const ExprNode&>(*e));
}

static bool uses_sqdist(const std::vector<Block>& blocks) {
    for (auto& block : blocks) {
        bool found = false;
        std::visit([&](const auto& b) {
            using T = std::decay_t<decltype(b)>;
            if constexpr (std::is_same_v<T, Sample>) {
                for (auto& a : b.dist.args) if (uses_sqdist_expr(a)) found = true;
            } else if constexpr (std::is_same_v<T, Observe>) {
                for (auto& a : b.dist.args) if (uses_sqdist_expr(a)) found = true;
                if (uses_sqdist_expr(b.observed)) found = true;
            } else if constexpr (std::is_same_v<T, Det>) {
                if (uses_sqdist_expr(b.value)) found = true;
            } else if constexpr (std::is_same_v<T, Constrain>) {
                if (uses_sqdist_expr(b.expr)) found = true;
            } else if constexpr (std::is_same_v<T, Factor>) {
                if (uses_sqdist_expr(b.expr)) found = true;
            } else if constexpr (std::is_same_v<T, Directive>) {
                if (uses_sqdist_expr(b.arg)) found = true;
            }
        }, block);
        if (found) return true;
    }
    return false;
}

// ─── Compile Block[] → PyMC code string ───

std::string compile_pymc(const std::vector<Block>& blocks) {
    std::vector<const Sample*> samples;
    std::vector<const Observe*> observes;
    std::vector<const Det*> dets;
    std::vector<const Constrain*> constraints;
    std::vector<const DataDecl*> data_decls;
    std::vector<const Directive*> directives;
    std::vector<const Factor*> factors;
    std::vector<const Declare*> declares;
    std::vector<const FuncDef*> funcdefs;
    int num_samples = 2000;

    for (auto& block : blocks) {
        std::visit([&](const auto& b) {
            using T = std::decay_t<decltype(b)>;
            if constexpr (std::is_same_v<T, Sample>) samples.push_back(&b);
            else if constexpr (std::is_same_v<T, Observe>) observes.push_back(&b);
            else if constexpr (std::is_same_v<T, Det>) dets.push_back(&b);
            else if constexpr (std::is_same_v<T, Constrain>) constraints.push_back(&b);
            else if constexpr (std::is_same_v<T, DataDecl>) data_decls.push_back(&b);
            else if constexpr (std::is_same_v<T, Directive>) {
                directives.push_back(&b);
                if (b.kind == "sample" && b.arg) {
                    if (auto* lit = std::get_if<Lit>(b.arg.get()))
                        num_samples = static_cast<int>(lit->value);
                }
            }
            else if constexpr (std::is_same_v<T, Factor>) factors.push_back(&b);
            else if constexpr (std::is_same_v<T, Declare>) declares.push_back(&b);
            else if constexpr (std::is_same_v<T, FuncDef>) funcdefs.push_back(&b);
        }, block);
    }

    bool has_optim = false;
    for (auto* d : directives) {
        if (d->kind == "minimize" || d->kind == "maximize" || d->kind == "satisfy")
            has_optim = true;
    }

    if (has_optim || !declares.empty()) {
        return "# ERROR: This model uses optimization directives/declarations, which are not supported by PyMC.\n"
               "# Use the Z3 backend for optimize/satisfy workflows.\n"
               "raise RuntimeError('PyMC backend only supports probabilistic sampling models')\n";
    }

    std::ostringstream out;

    // ── Preamble ──
    out << "import numpy as np\n";
    out << "import pymc as pm\n";
    out << "import pytensor.tensor as pt\n\n";

    if (uses_sqdist(blocks)) {
        out << "def sqdist(a, b):\n";
        out << "    a2 = pt.sum(a * a, axis=-1, keepdims=True)\n";
        out << "    b2 = pt.sum(b * b, axis=-1, keepdims=True)\n";
        out << "    return a2 - 2 * pt.dot(a, b.T) + b2.T\n\n";
    }

    // Inline function definitions
    for (auto* fd : funcdefs) {
        out << "def " << fd->name << "(";
        for (size_t i = 0; i < fd->params.size(); i++) {
            if (i > 0) out << ", ";
            out << fd->params[i];
        }
        out << "):\n";
        out << "    return " << emit_expr(fd->body) << "\n\n";
    }

    if (!data_decls.empty()) {
        out << "# --- data ---\n";
        for (auto* d : data_decls)
            out << "# " << d->name << " = ...  # provide externally\n";
        out << "\n";
    }

    out << "with pm.Model() as model:\n";

    // Priors / latent variables
    for (auto* s : samples) {
        bool needs_loop = !s->ranges.empty() && block_needs_loop(s->dist, nullptr, s->ranges);

        if (s->ranges.empty()) {
            out << "    " << s->name << " = "
                << emit_single_dist(s->dist, "\"" + s->name + "\"", nullptr, "", s->trunc) << "\n";
            continue;
        }

        auto& r = s->ranges[0];
        if (needs_loop) {
            out << "    " << s->name << "_vals = []\n";
            out << "    for " << r.var << " in range(" << emit_expr(r.lo) << ", "
                << emit_expr(r.hi) << " + 1):\n";
            if (r.filter) {
                out << "        if " << emit_expr(r.filter) << ":\n";
                out << "            " << s->name << "_vals.append("
                    << emit_single_dist(
                           s->dist,
                           "f\"" + s->name + "_{" + r.var + "}\"",
                           nullptr,
                           "",
                           s->trunc)
                    << ")\n";
            } else {
                out << "        " << s->name << "_vals.append("
                    << emit_single_dist(
                           s->dist,
                           "f\"" + s->name + "_{" + r.var + "}\"",
                           nullptr,
                           "",
                           s->trunc)
                    << ")\n";
            }
            out << "    " << s->name << " = pt.stack(" << s->name << "_vals)\n";
        } else {
            set_plate_context(s->ranges);
            out << "    " << s->name << " = "
                << emit_single_dist(
                       s->dist,
                       "\"" + s->name + "\"",
                       nullptr,
                       range_size_expr(r),
                       s->trunc)
                << "\n";
            clear_plate_context();
        }
    }
    if (!samples.empty()) out << "\n";

    // Deterministics
    for (auto* d : dets) {
        out << "    " << d->name << " = pm.Deterministic(\"" << d->name
            << "\", " << emit_expr(d->value) << ")\n";
    }
    if (!dets.empty()) out << "\n";

    // Observations
    for (auto* o : observes) {
        bool needs_loop = !o->ranges.empty() && block_needs_loop(o->dist, o->observed, o->ranges);

        if (o->ranges.empty()) {
            out << "    " << o->name << " = "
                << emit_single_dist(o->dist, "\"" + o->name + "\"", o->observed, "", o->trunc)
                << "\n";
            continue;
        }

        auto& r = o->ranges[0];
        if (needs_loop) {
            out << "    for " << r.var << " in range(" << emit_expr(r.lo) << ", "
                << emit_expr(r.hi) << " + 1):\n";
            if (r.filter) {
                out << "        if " << emit_expr(r.filter) << ":\n";
                out << "            " << emit_single_dist(
                           o->dist,
                           "f\"" + o->name + "_{" + r.var + "}\"",
                           o->observed,
                           "",
                           o->trunc)
                    << "\n";
            } else {
                out << "        " << emit_single_dist(
                           o->dist,
                           "f\"" + o->name + "_{" + r.var + "}\"",
                           o->observed,
                           "",
                           o->trunc)
                    << "\n";
            }
        } else {
            set_plate_context(o->ranges);
            out << "    " << o->name << " = "
                << emit_single_dist(
                       o->dist,
                       "\"" + o->name + "\"",
                       o->observed,
                       range_size_expr(r),
                       o->trunc)
                << "\n";
            clear_plate_context();
        }
    }
    if (!observes.empty()) out << "\n";

    // User factors
    for (size_t i = 0; i < factors.size(); i++) {
        out << "    pm.Potential(\"factor_" << i << "\", "
            << emit_expr(factors[i]->expr) << ")\n";
    }
    if (!factors.empty()) out << "\n";

    // Hard constraints as -inf potentials when violated
    for (size_t i = 0; i < constraints.size(); i++) {
        out << "    pm.Potential(\"constraint_" << i << "\", pt.switch("
            << emit_expr(constraints[i]->expr) << ", 0.0, -np.inf))\n";
    }
    if (!constraints.empty()) out << "\n";

    out << "    trace = pm.sample(draws=" << num_samples
        << ", tune=max(1000, " << num_samples
        << " // 4), chains=4, target_accept=0.9, return_inferencedata=True)\n";

    return out.str();
}

// ─── Module mode: compile Block[] → PyMC Python module ───

std::string compile_pymc_module(const std::vector<Block>& blocks) {
    std::vector<const Sample*> samples;
    std::vector<const Observe*> observes;
    std::vector<const Det*> dets;
    std::vector<const Constrain*> constraints;
    std::vector<const DataDecl*> data_decls;
    std::vector<const Directive*> directives;
    std::vector<const Factor*> factors;
    std::vector<const Declare*> declares;
    std::vector<const FuncDef*> funcdefs;
    int num_samples = 2000;

    for (auto& block : blocks) {
        std::visit([&](const auto& b) {
            using T = std::decay_t<decltype(b)>;
            if constexpr (std::is_same_v<T, Sample>) samples.push_back(&b);
            else if constexpr (std::is_same_v<T, Observe>) observes.push_back(&b);
            else if constexpr (std::is_same_v<T, Det>) dets.push_back(&b);
            else if constexpr (std::is_same_v<T, Constrain>) constraints.push_back(&b);
            else if constexpr (std::is_same_v<T, DataDecl>) data_decls.push_back(&b);
            else if constexpr (std::is_same_v<T, Directive>) {
                directives.push_back(&b);
                if (b.kind == "sample" && b.arg) {
                    if (auto* lit = std::get_if<Lit>(b.arg.get()))
                        num_samples = static_cast<int>(lit->value);
                }
            }
            else if constexpr (std::is_same_v<T, Factor>) factors.push_back(&b);
            else if constexpr (std::is_same_v<T, Declare>) declares.push_back(&b);
            else if constexpr (std::is_same_v<T, FuncDef>) funcdefs.push_back(&b);
        }, block);
    }

    bool has_optim = false;
    for (auto* d : directives) {
        if (d->kind == "minimize" || d->kind == "maximize" || d->kind == "satisfy")
            has_optim = true;
    }

    if (has_optim || !declares.empty()) {
        return "# ERROR: This model uses optimization directives/declarations, which are not supported by PyMC.\n"
               "# Use the Z3 backend for optimize/satisfy workflows.\n"
               "raise RuntimeError('PyMC backend only supports probabilistic sampling models')\n";
    }

    std::ostringstream out;

    // ── Preamble ──
    out << "import numpy as np\n";
    out << "import pymc as pm\n";
    out << "import pytensor.tensor as pt\n\n";

    if (uses_sqdist(blocks)) {
        out << "def sqdist(a, b):\n";
        out << "    a2 = pt.sum(a * a, axis=-1, keepdims=True)\n";
        out << "    b2 = pt.sum(b * b, axis=-1, keepdims=True)\n";
        out << "    return a2 - 2 * pt.dot(a, b.T) + b2.T\n\n";
    }

    // Inline function definitions
    for (auto* fd : funcdefs) {
        out << "def " << fd->name << "(";
        for (size_t i = 0; i < fd->params.size(); i++) {
            if (i > 0) out << ", ";
            out << fd->params[i];
        }
        out << "):\n";
        out << "    return " << emit_expr(fd->body) << "\n\n";
    }

    // ── create_model ──
    out << "def create_model(data):\n";
    if (!data_decls.empty()) {
        for (auto* d : data_decls)
            out << "    " << d->name << " = data['" << d->name << "']\n";
        out << "\n";
    }

    out << "    with pm.Model() as model:\n";

    // Priors / latent variables
    for (auto* s : samples) {
        bool needs_loop = !s->ranges.empty() && block_needs_loop(s->dist, nullptr, s->ranges);

        if (s->ranges.empty()) {
            out << "        " << s->name << " = "
                << emit_single_dist(s->dist, "\"" + s->name + "\"", nullptr, "", s->trunc) << "\n";
            continue;
        }

        auto& r = s->ranges[0];
        if (needs_loop) {
            out << "        " << s->name << "_vals = []\n";
            out << "        for " << r.var << " in range(" << emit_expr(r.lo) << ", "
                << emit_expr(r.hi) << " + 1):\n";
            if (r.filter) {
                out << "            if " << emit_expr(r.filter) << ":\n";
                out << "                " << s->name << "_vals.append("
                    << emit_single_dist(s->dist, "f\"" + s->name + "_{" + r.var + "}\"",
                                        nullptr, "", s->trunc)
                    << ")\n";
            } else {
                out << "            " << s->name << "_vals.append("
                    << emit_single_dist(s->dist, "f\"" + s->name + "_{" + r.var + "}\"",
                                        nullptr, "", s->trunc)
                    << ")\n";
            }
            out << "        " << s->name << " = pt.stack(" << s->name << "_vals)\n";
        } else {
            set_plate_context(s->ranges);
            out << "        " << s->name << " = "
                << emit_single_dist(s->dist, "\"" + s->name + "\"", nullptr,
                                    range_size_expr(r), s->trunc)
                << "\n";
            clear_plate_context();
        }
    }
    if (!samples.empty()) out << "\n";

    // Deterministics
    for (auto* d : dets) {
        out << "        " << d->name << " = pm.Deterministic(\"" << d->name
            << "\", " << emit_expr(d->value) << ")\n";
    }
    if (!dets.empty()) out << "\n";

    // Observations
    for (auto* o : observes) {
        bool needs_loop = !o->ranges.empty() && block_needs_loop(o->dist, o->observed, o->ranges);

        if (o->ranges.empty()) {
            out << "        " << o->name << " = "
                << emit_single_dist(o->dist, "\"" + o->name + "\"", o->observed, "", o->trunc)
                << "\n";
            continue;
        }

        auto& r = o->ranges[0];
        if (needs_loop) {
            out << "        for " << r.var << " in range(" << emit_expr(r.lo) << ", "
                << emit_expr(r.hi) << " + 1):\n";
            if (r.filter) {
                out << "            if " << emit_expr(r.filter) << ":\n";
                out << "                " << emit_single_dist(
                           o->dist, "f\"" + o->name + "_{" + r.var + "}\"",
                           o->observed, "", o->trunc)
                    << "\n";
            } else {
                out << "            " << emit_single_dist(
                           o->dist, "f\"" + o->name + "_{" + r.var + "}\"",
                           o->observed, "", o->trunc)
                    << "\n";
            }
        } else {
            set_plate_context(o->ranges);
            out << "        " << o->name << " = "
                << emit_single_dist(o->dist, "\"" + o->name + "\"", o->observed,
                                    range_size_expr(r), o->trunc)
                << "\n";
            clear_plate_context();
        }
    }
    if (!observes.empty()) out << "\n";

    // User factors
    for (size_t i = 0; i < factors.size(); i++) {
        out << "        pm.Potential(\"factor_" << i << "\", "
            << emit_expr(factors[i]->expr) << ")\n";
    }
    if (!factors.empty()) out << "\n";

    // Hard constraints
    for (size_t i = 0; i < constraints.size(); i++) {
        out << "        pm.Potential(\"constraint_" << i << "\", pt.switch("
            << emit_expr(constraints[i]->expr) << ", 0.0, -np.inf))\n";
    }
    if (!constraints.empty()) out << "\n";

    out << "    return model\n\n";

    // ── run_inference ──
    out << "def run_inference(data, **kwargs):\n";
    out << "    model = create_model(data)\n";
    out << "    with model:\n";
    out << "        trace = pm.sample(\n";
    out << "            draws=kwargs.get('draws', " << num_samples << "),\n";
    out << "            tune=kwargs.get('tune', max(1000, " << num_samples << " // 4)),\n";
    out << "            chains=kwargs.get('chains', 4),\n";
    out << "            target_accept=kwargs.get('target_accept', 0.9),\n";
    out << "            return_inferencedata=True\n";
    out << "        )\n";
    out << "    return trace\n";

    return out.str();
}

} // namespace statsim
