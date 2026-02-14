#include "../types.h"
#include <sstream>
#include <map>
#include <set>
#include <stdexcept>

namespace statsim {

// ─── Plate context: when emitting plated expressions, strip [plate_var] indexing ───

static thread_local std::set<std::string> plate_vars;

// ─── Expression → JavaScript string ───

static std::string emit_expr(const Expr& e);

static std::string emit_expr(const ExprPtr& e) {
    if (!e) return "null";
    return emit_expr(*e);
}

// Plain JS expression emitter for array indices (.gather() needs int, not float tensor)
static std::string emit_js_expr(const ExprPtr& e);
static std::string emit_js_expr(const ExprPtr& e) {
    if (!e) return "0";
    return std::visit([](const auto& node) -> std::string {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, Lit>) {
            return std::to_string(static_cast<int>(node.value));
        }
        else if constexpr (std::is_same_v<T, Ref>) {
            return node.name;
        }
        else if constexpr (std::is_same_v<T, BinOp>) {
            return "(" + emit_js_expr(node.lhs) + " " + node.op + " " + emit_js_expr(node.rhs) + ")";
        }
        else if constexpr (std::is_same_v<T, UnaryOp>) {
            return node.op + emit_js_expr(node.operand);
        }
        // Fall back to tf expression for complex cases
        return emit_expr(std::make_shared<Expr>(node));
    }, static_cast<const ExprNode&>(*e));
}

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
            if (node.name == "pi") return "Math.PI";
            if (node.name == "e") return "Math.E";
            if (node.name == "I") return "tf.eye(N)";
            return node.name;
        }
        else if constexpr (std::is_same_v<T, BinOp>) {
            auto l = emit_expr(node.lhs);
            auto r = emit_expr(node.rhs);
            if (node.op == "^") return "tf.pow(" + l + ", " + r + ")";
            if (node.op == "@") return "tf.dot(" + l + ", " + r + ")";
            if (node.op == "+") return "tf.add(" + l + ", " + r + ")";
            if (node.op == "-") return "tf.sub(" + l + ", " + r + ")";
            if (node.op == "*") return "tf.mul(" + l + ", " + r + ")";
            if (node.op == "/") return "tf.div(" + l + ", " + r + ")";
            if (node.op == "%") return "tf.mod(" + l + ", " + r + ")";
            if (node.op == ">")  return "tf.greater(" + l + ", " + r + ")";
            if (node.op == "<")  return "tf.less(" + l + ", " + r + ")";
            if (node.op == ">=") return "tf.greaterEqual(" + l + ", " + r + ")";
            if (node.op == "<=") return "tf.lessEqual(" + l + ", " + r + ")";
            if (node.op == "==") return "tf.equal(" + l + ", " + r + ")";
            if (node.op == "!=") return "tf.notEqual(" + l + ", " + r + ")";
            return "(" + l + " " + node.op + " " + r + ")";
        }
        else if constexpr (std::is_same_v<T, UnaryOp>) {
            auto o = emit_expr(node.operand);
            if (node.op == "-") return "tf.neg(" + o + ")";
            if (node.op == "!") return "tf.logicalNot(" + o + ")";
            return node.op + o;
        }
        else if constexpr (std::is_same_v<T, Call>) {
            static const std::map<std::string, std::string> fn_map = {
                {"exp", "tf.exp"}, {"log", "tf.log"}, {"sqrt", "tf.sqrt"}, {"abs", "tf.abs"},
                {"sin", "tf.sin"}, {"cos", "tf.cos"}, {"tan", "tf.tan"},
                {"sum", "tf.sum"}, {"prod", "tf.prod"}, {"mean", "tf.mean"},
                {"diag", "tf.diag"}, {"inv", "tf.matrixInverse"}, {"det", "tf.det"},
                {"tr", "tf.trace"}, {"dot", "tf.dot"}, {"softmax", "tf.softmax"},
                {"expit", "tf.sigmoid"}, {"logit", "tf.logit"},
            };

            std::string args_str;
            for (size_t i = 0; i < node.args.size(); i++) {
                if (i > 0) args_str += ", ";
                args_str += emit_expr(node.args[i]);
            }

            auto it = fn_map.find(node.name);
            if (it != fn_map.end()) return it->second + "(" + args_str + ")";
            if (node.name == "chol") return "tf.linalg.cholesky(" + args_str + ")";
            if (node.name == "var") return "tf.moments(" + args_str + ").variance";
            if (node.name == "sd") return "tf.sqrt(tf.moments(" + args_str + ").variance)";
            if (node.name == "outer") return "tf.outerProduct(" + args_str + ")";
            if (node.name == "sqdist") return "sqdist(" + args_str + ")";
            return node.name + "(" + args_str + ")";
        }
        else if constexpr (std::is_same_v<T, Index>) {
            auto target = emit_expr(node.target);

            // Plate-aware: if indexing by a plate variable, strip the index (vectorize)
            if (node.indices.size() == 1 && node.indices[0]) {
                // Simple plate variable reference: x[i] → x
                if (auto* ref = std::get_if<Ref>(node.indices[0].get())) {
                    if (plate_vars.count(ref->name)) {
                        return target;  // strip index — vectorized
                    }
                }
                // DO NOT strip offset indices (y[t-1]) — these need loop emission
                // They fall through to regular .gather() emission
            }

            // Non-plate indexing → .gather() with plain JS index (int required)
            if (node.indices.size() == 1 && node.indices[0]) {
                return target + ".gather(" + emit_js_expr(node.indices[0]) + ")";
            }
            std::string idx;
            for (size_t i = 0; i < node.indices.size(); i++) {
                if (i > 0) idx += ", ";
                idx += node.indices[i] ? emit_expr(node.indices[i]) : ":";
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
            return "tf.where(" + emit_expr(node.cond) + ", " +
                   emit_expr(node.then_val) + ", " +
                   emit_expr(node.else_val) + ")";
        }
        else if constexpr (std::is_same_v<T, Transpose>) {
            return "tf.transpose(" + emit_expr(node.operand) + ")";
        }
        return "/* unknown */";
    }, static_cast<const ExprNode&>(e));
}

// ─── Check if a plate needs loop-based emission ───
// Returns true if expressions reference plate vars in non-simple-index ways
// (offset indexing like y[t-1], or plate var in non-index context like if(t < tau))

static bool expr_needs_loop(const ExprPtr& e, const std::set<std::string>& pvars) {
    if (!e) return false;
    return std::visit([&](const auto& node) -> bool {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, Ref>) {
            // Plate var used as a plain reference (not in index) → needs loop
            return pvars.count(node.name) > 0;
        }
        else if constexpr (std::is_same_v<T, Index>) {
            if (node.indices.size() == 1 && node.indices[0]) {
                // Simple plate var index x[i] → vectorizable, don't recurse into index
                if (auto* ref = std::get_if<Ref>(node.indices[0].get())) {
                    if (pvars.count(ref->name))
                        return expr_needs_loop(node.target, pvars);
                }
                // Offset index x[t-1] → needs loop
                if (auto* bin = std::get_if<BinOp>(node.indices[0].get())) {
                    if (auto* ref = std::get_if<Ref>(bin->lhs.get())) {
                        if (pvars.count(ref->name)) return true;
                    }
                }
            }
            // Recurse into target and non-plate indices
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
    std::set<std::string> pvars;
    for (auto& r : ranges) pvars.insert(r.var);
    for (auto& a : dist.args)
        if (expr_needs_loop(a, pvars)) return true;
    if (observed && expr_needs_loop(observed, pvars)) return true;
    return false;
}

// ─── Distribution → TFP.js constructor ───

struct DistInfo {
    std::string tfpjs_name;
    std::vector<std::string> param_names;
};

static const std::map<std::string, DistInfo>& dist_map() {
    static const std::map<std::string, DistInfo> m = {
        {"N",          {"Normal",              {"loc", "scale"}}},
        {"LogN",       {"LogNormal",           {"loc", "scale"}}},
        {"HalfN",      {"Normal",              {"loc", "scale"}}},
        {"StudentT",   {"StudentT",            {"df", "loc", "scale"}}},
        {"Cauchy",     {"StudentT",            {"df", "loc", "scale"}}},
        {"HalfCauchy", {"StudentT",            {"df", "loc", "scale"}}},
        {"Exp",        {"Exponential",         {"rate"}}},
        {"Gamma",      {"Gamma",               {"concentration", "rate"}}},
        {"InvGamma",   {"InverseGamma",        {"concentration", "rate"}}},
        {"Beta",       {"Beta",                {"concentration1", "concentration0"}}},
        {"Uniform",    {"Uniform",             {"low", "high"}}},
        {"Poisson",    {"Poisson",             {"rate"}}},
        {"Bin",        {"Binomial",            {"totalCount", "probs"}}},
        {"NegBin",     {"NegativeBinomial",    {"totalCount", "probs"}}},
        {"Bernoulli",  {"Bernoulli",           {"probs"}}},
        {"Categorical",{"Categorical",         {"probs"}}},
        {"Dirichlet",  {"Dirichlet",           {"concentration"}}},
        {"DiscreteUniform", {"Uniform",      {"low", "high"}}},
    };
    return m;
}

// Emit a distribution constructor, including special cases
static std::string emit_dist(const DistCall& dist);

// Emit a Call node as a distribution constructor (for Mix component args)
static std::string emit_call_as_dist(const Call& call) {
    auto it = dist_map().find(call.name);
    if (it != dist_map().end()) {
        const auto& info = it->second;
        std::string params = "{ ";
        for (size_t i = 0; i < call.args.size() && i < info.param_names.size(); i++) {
            if (i > 0) params += ", ";
            params += info.param_names[i] + ": " + emit_expr(call.args[i]);
        }
        params += " }";
        return "new tfd." + info.tfpjs_name + "(" + params + ")";
    }
    // Unknown distribution — emit generically
    std::string args;
    for (size_t i = 0; i < call.args.size(); i++) {
        if (i > 0) args += ", ";
        args += emit_expr(call.args[i]);
    }
    return "new tfd." + call.name + "({ " + args + " })";
}

static std::string emit_dist(const DistCall& dist) {
    // Special: Mix(weights, ComponentDist)
    if (dist.name == "Mix" && dist.args.size() >= 2) {
        // The component arg may be a Call node (parsed as function call, actually a dist)
        std::string comp_str;
        if (auto* call = std::get_if<Call>(dist.args[1].get())) {
            comp_str = emit_call_as_dist(*call);
        } else {
            comp_str = emit_expr(dist.args[1]);
        }
        return "new tfd.MixtureSameFamily({ mixtureDist: new tfd.Categorical({ probs: " +
               emit_expr(dist.args[0]) + " }), componentDist: " + comp_str + " })";
    }

    // Special: MvN → MultivariateNormalTriL (full covariance via Cholesky)
    if (dist.name == "MvN" && dist.args.size() >= 2) {
        std::string loc = emit_expr(dist.args[0]);
        std::string cov = emit_expr(dist.args[1]);
        return "new tfd.MultivariateNormalTriL({ loc: " + loc +
               ", scaleTril: tfp.math.cholesky(" + cov + ") })";
    }

    auto it = dist_map().find(dist.name);
    if (it == dist_map().end()) {
        std::string args;
        for (size_t i = 0; i < dist.args.size(); i++) {
            if (i > 0) args += ", ";
            args += emit_expr(dist.args[i]);
        }
        return "new tfd." + dist.name + "({ " + args + " })";
    }

    const auto& info = it->second;
    std::string params = "{ ";

    if (dist.name == "HalfN") {
        params += "loc: 0, scale: " + emit_expr(dist.args[0]);
    } else if (dist.name == "Cauchy") {
        params += "df: 1, loc: " + emit_expr(dist.args[0]) +
                  ", scale: " + emit_expr(dist.args[1]);
    } else if (dist.name == "HalfCauchy") {
        params += "df: 1, loc: 0, scale: " + emit_expr(dist.args[0]);
    } else {
        for (size_t i = 0; i < dist.args.size() && i < info.param_names.size(); i++) {
            if (i > 0) params += ", ";
            params += info.param_names[i] + ": " + emit_expr(dist.args[i]);
        }
    }

    params += " }";
    return "new tfd." + info.tfpjs_name + "(" + params + ")";
}

// ─── Determine bijector for a sampled variable ───

static std::string bijector_for(const DistCall& dist) {
    if (dist.name == "HalfN" || dist.name == "HalfCauchy" || dist.name == "Exp" ||
        dist.name == "Gamma" || dist.name == "InvGamma" || dist.name == "LogN") {
        return "new tfp.bijectors.Softplus()";
    }
    if (dist.name == "Beta") {
        return "new tfp.bijectors.Sigmoid()";
    }
    if (dist.name == "Dirichlet") {
        return "new tfp.bijectors.Identity()";  // SoftmaxCentered not in TFP.js yet
    }
    return "new tfp.bijectors.Identity()";
}

// Helper: set plate_vars from ranges
static void set_plate_context(const std::vector<Range>& ranges) {
    plate_vars.clear();
    for (auto& r : ranges) plate_vars.insert(r.var);
}

static void clear_plate_context() {
    plate_vars.clear();
}

// ─── Emit initial state for a sampled variable ───

static std::string emit_initial_state(const Sample* s) {
    if (s->dist.name == "Beta" || s->dist.name == "Bernoulli")
        return "tf.scalar(0.5)";
    if (s->dist.name == "HalfN" || s->dist.name == "HalfCauchy" ||
        s->dist.name == "Exp" || s->dist.name == "Gamma" || s->dist.name == "LogN")
        return "tf.scalar(1)";
    if (s->dist.name == "Dirichlet") {
        // Uniform simplex vector: 1/K for each component
        if (!s->dist.args.empty()) {
            if (auto* arr = std::get_if<Array>(s->dist.args[0].get())) {
                int k = arr->elements.size();
                std::ostringstream os;
                os << "tf.div(tf.ones([" << k << "]), " << k << ")";
                return os.str();
            } else {
                return "tf.div(tf.ones([K]), K)";
            }
        }
        return "tf.scalar(0.5)";
    }
    if (s->dist.name == "MvN") {
        // Zero vector of appropriate dimension
        return "tf.zeros([N])";
    }
    if (!s->ranges.empty()) {
        return "tf.zeros([" + emit_expr(s->ranges[0].hi) + "])";
    }
    return "tf.scalar(0)";
}

// ─── Check if model uses sqdist function ───

// ─── Check if model uses a specific distribution ───

static bool uses_dist(const std::vector<Block>& blocks, const std::string& dist_name) {
    for (auto& block : blocks) {
        bool found = false;
        std::visit([&](const auto& b) {
            using T = std::decay_t<decltype(b)>;
            if constexpr (std::is_same_v<T, Sample>) {
                if (b.dist.name == dist_name) found = true;
            }
            else if constexpr (std::is_same_v<T, Observe>) {
                if (b.dist.name == dist_name) found = true;
                // Check Mix component distribution
                if (b.dist.name == "Mix" && b.dist.args.size() >= 2) {
                    if (auto* call = std::get_if<Call>(b.dist.args[1].get()))
                        if (call->name == dist_name) found = true;
                }
            }
        }, block);
        if (found) return true;
    }
    return false;
}

// ─── Check if model uses sqdist function ───

static bool uses_sqdist(const std::vector<Block>& blocks) {
    for (auto& block : blocks) {
        bool found = false;
        std::visit([&](const auto& b) {
            using T = std::decay_t<decltype(b)>;
            if constexpr (std::is_same_v<T, Det>) {
                // Simple check: if the expression string contains sqdist
                // More robust: walk the AST
                auto check = [&](const ExprPtr& e, auto& self) -> void {
                    if (!e) return;
                    if (auto* call = std::get_if<Call>(e.get())) {
                        if (call->name == "sqdist") found = true;
                        for (auto& a : call->args) self(a, self);
                    }
                    else if (auto* bin = std::get_if<BinOp>(e.get())) {
                        self(bin->lhs, self);
                        self(bin->rhs, self);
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

// ─── Collect unknown function calls (not in fn_map) ───

static const std::set<std::string> known_functions = {
    "exp", "log", "sqrt", "abs", "sin", "cos", "tan",
    "sum", "prod", "mean", "diag", "inv", "det", "tr",
    "dot", "softmax", "expit", "logit",
    "chol", "var", "sd", "outer", "sqdist",
    "if",  // special-cased in parser as IfExpr, but just in case
    "cumsum",
};

static void collect_calls_expr(const ExprPtr& e, std::set<std::string>& out,
                               const std::set<std::string>& funcdef_names) {
    if (!e) return;
    std::visit([&](const auto& node) {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, Call>) {
            if (!known_functions.count(node.name) && !funcdef_names.count(node.name))
                out.insert(node.name);
            for (auto& a : node.args) collect_calls_expr(a, out, funcdef_names);
        }
        else if constexpr (std::is_same_v<T, BinOp>) {
            collect_calls_expr(node.lhs, out, funcdef_names);
            collect_calls_expr(node.rhs, out, funcdef_names);
        }
        else if constexpr (std::is_same_v<T, UnaryOp>) {
            collect_calls_expr(node.operand, out, funcdef_names);
        }
        else if constexpr (std::is_same_v<T, Index>) {
            collect_calls_expr(node.target, out, funcdef_names);
            for (auto& idx : node.indices) collect_calls_expr(idx, out, funcdef_names);
        }
        else if constexpr (std::is_same_v<T, Array>) {
            for (auto& el : node.elements) collect_calls_expr(el, out, funcdef_names);
        }
        else if constexpr (std::is_same_v<T, IfExpr>) {
            collect_calls_expr(node.cond, out, funcdef_names);
            collect_calls_expr(node.then_val, out, funcdef_names);
            collect_calls_expr(node.else_val, out, funcdef_names);
        }
        else if constexpr (std::is_same_v<T, Transpose>) {
            collect_calls_expr(node.operand, out, funcdef_names);
        }
    }, static_cast<const ExprNode&>(*e));
}

static std::set<std::string> collect_unknown_calls(
    const std::vector<Block>& blocks,
    const std::set<std::string>& funcdef_names
) {
    std::set<std::string> result;
    for (auto& block : blocks) {
        std::visit([&](const auto& b) {
            using T = std::decay_t<decltype(b)>;
            if constexpr (std::is_same_v<T, Sample>) {
                for (auto& a : b.dist.args) collect_calls_expr(a, result, funcdef_names);
            } else if constexpr (std::is_same_v<T, Observe>) {
                for (auto& a : b.dist.args) collect_calls_expr(a, result, funcdef_names);
                collect_calls_expr(b.observed, result, funcdef_names);
            } else if constexpr (std::is_same_v<T, Det>) {
                collect_calls_expr(b.value, result, funcdef_names);
            } else if constexpr (std::is_same_v<T, Constrain>) {
                collect_calls_expr(b.expr, result, funcdef_names);
            } else if constexpr (std::is_same_v<T, Factor>) {
                collect_calls_expr(b.expr, result, funcdef_names);
            } else if constexpr (std::is_same_v<T, Directive>) {
                collect_calls_expr(b.arg, result, funcdef_names);
            }
        }, block);
    }
    return result;
}

// ─── Compile Block[] → TFP.js code string ───

std::string compile_tfpjs(const std::vector<Block>& blocks) {
    std::ostringstream out;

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
            if constexpr (std::is_same_v<T, Sample>)    samples.push_back(&b);
            else if constexpr (std::is_same_v<T, Observe>)   observes.push_back(&b);
            else if constexpr (std::is_same_v<T, Det>)       dets.push_back(&b);
            else if constexpr (std::is_same_v<T, Constrain>) constraints.push_back(&b);
            else if constexpr (std::is_same_v<T, DataDecl>)  data_decls.push_back(&b);
            else if constexpr (std::is_same_v<T, Directive>) {
                directives.push_back(&b);
                if (b.kind == "sample" && b.arg) {
                    if (auto* lit = std::get_if<Lit>(b.arg.get()))
                        num_samples = static_cast<int>(lit->value);
                }
            }
            else if constexpr (std::is_same_v<T, Factor>)   factors.push_back(&b);
            else if constexpr (std::is_same_v<T, Declare>)  declares.push_back(&b);
            else if constexpr (std::is_same_v<T, FuncDef>)  funcdefs.push_back(&b);
        }, block);
    }

    bool is_optim = false;
    for (auto* d : directives) {
        if (d->kind == "minimize" || d->kind == "maximize" || d->kind == "satisfy")
            is_optim = true;
    }

    // ── Preamble ──
    out << "import tf from '@tensorflow/tfjs'\n";
    out << "import tfp from 'tfpjs'\n";
    out << "const tfd = tfp.distributions\n";
    if (!is_optim) out << "const tfm = tfp.mcmc\n";
    out << "\n";

    // Emit sqdist helper if used
    if (uses_sqdist(blocks)) {
        out << "// Squared Euclidean distance matrix\n";
        out << "function sqdist (a, b) {\n";
        out << "  const a2 = tf.sum(tf.mul(a, a), -1, true)\n";
        out << "  const b2 = tf.sum(tf.mul(b, b), -1, true)\n";
        out << "  return tf.add(tf.sub(a2, tf.mul(2, tf.dot(a, tf.transpose(b)))), tf.transpose(b2))\n";
        out << "}\n\n";
    }

    // Emit Binomial polyfill if used (not in TFP.js core)
    if (uses_dist(blocks, "Bin")) {
        out << "// Binomial distribution polyfill\n";
        out << "tfd.Binomial = class {\n";
        out << "  constructor ({ totalCount, probs }) { this.n = typeof totalCount === 'number' ? tf.scalar(totalCount) : totalCount; this.p = probs }\n";
        out << "  logProb (k) {\n";
        out << "    const kk = typeof k === 'number' ? tf.scalar(k) : k\n";
        out << "    const logC = tf.sub(tf.sub(tfp.math.logGamma(tf.add(this.n, 1)), tfp.math.logGamma(tf.add(kk, 1))), tfp.math.logGamma(tf.add(tf.sub(this.n, kk), 1)))\n";
        out << "    return tf.add(logC, tf.add(tf.mul(kk, tf.log(this.p)), tf.mul(tf.sub(this.n, kk), tf.log(tf.sub(tf.scalar(1), this.p)))))\n";
        out << "  }\n";
        out << "}\n\n";
    }

    // Emit MultivariateNormalTriL polyfill if MvN is used
    if (uses_dist(blocks, "MvN")) {
        out << "// MultivariateNormalTriL polyfill (full covariance via Cholesky)\n";
        out << "tfd.MultivariateNormalTriL = class {\n";
        out << "  constructor ({ loc, scaleTril }) {\n";
        out << "    this._loc = typeof loc === 'number' ? tf.fill([scaleTril.shape[0]], loc) : (loc instanceof tf.Tensor ? loc : tf.tensor(loc))\n";
        out << "    this._L = scaleTril\n";
        out << "  }\n";
        out << "  logProb (x) {\n";
        out << "    const xx = x instanceof tf.Tensor ? x : tf.tensor(x)\n";
        out << "    const d = this._L.shape[0]\n";
        out << "    const diff = tf.sub(xx, this._loc).expandDims(1)\n";
        out << "    const solve = tfp.math.triangularSolve(this._L, diff)\n";
        out << "    const maha = tf.sum(tf.mul(solve, solve))\n";
        out << "    const diagVals = tf.linalg.bandPart(this._L, 0, 0).sum(-1)\n";
        out << "    const logDiag = tf.sum(tf.log(tf.abs(diagVals)))\n";
        out << "    return tf.mul(-0.5, tf.add(tf.add(tf.scalar(d * Math.log(2 * Math.PI)), tf.mul(2, logDiag)), maha))\n";
        out << "  }\n";
        out << "}\n\n";
    }

    // Emit NegativeBinomial polyfill if used
    if (uses_dist(blocks, "NegBin")) {
        out << "// NegativeBinomial distribution polyfill\n";
        out << "tfd.NegativeBinomial = class {\n";
        out << "  constructor ({ totalCount, probs }) { this.r = typeof totalCount === 'number' ? tf.scalar(totalCount) : totalCount; this.p = probs }\n";
        out << "  logProb (k) {\n";
        out << "    const kk = typeof k === 'number' ? tf.scalar(k) : k\n";
        out << "    const logC = tf.sub(tf.sub(tfp.math.logGamma(tf.add(kk, this.r)), tfp.math.logGamma(tf.add(kk, 1))), tfp.math.logGamma(this.r))\n";
        out << "    return tf.add(logC, tf.add(tf.mul(this.r, tf.log(this.p)), tf.mul(kk, tf.log(tf.sub(tf.scalar(1), this.p)))))\n";
        out << "  }\n";
        out << "}\n\n";
    }

    // Inline function definitions
    for (auto* fd : funcdefs) {
        out << "function " << fd->name << " (";
        for (size_t i = 0; i < fd->params.size(); i++) {
            if (i > 0) out << ", ";
            out << fd->params[i];
        }
        out << ") {\n";
        out << "  return " << emit_expr(fd->body) << "\n";
        out << "}\n\n";
    }

    if (!data_decls.empty()) {
        out << "// --- data ---\n";
        for (auto* d : data_decls)
            out << "// const " << d->name << " = ...  // provide externally\n";
        out << "\n";
    }

    if (is_optim) {
        // ── Optimization mode ──
        out << "// --- optimization ---\n";
        for (auto* d : declares) {
            if (!d->ranges.empty()) {
                // Plated declaration: vector variable
                auto& r = d->ranges[0];
                out << "const " << d->name << "_raw = tf.variable(tf.fill(["
                    << emit_expr(r.hi) << "], 0.5))\n";
            } else {
                out << "const " << d->name << "_raw = tf.variable(tf.scalar(0.5))\n";
            }
        }
        out << "\n";

        out << "function loss () {\n";
        out << "  return tf.tidy(() => {\n";
        for (auto* d : declares) {
            if (d->bound_lo && d->bound_hi) {
                out << "    const " << d->name << " = tf.add(tf.mul(tf.sigmoid("
                    << d->name << "_raw), tf.sub("
                    << emit_expr(d->bound_hi) << ", " << emit_expr(d->bound_lo)
                    << ")), " << emit_expr(d->bound_lo) << ")\n";
            } else {
                out << "    const " << d->name << " = " << d->name << "_raw\n";
            }
        }
        for (auto* d : dets)
            out << "    const " << d->name << " = " << emit_expr(d->value) << "\n";

        // Emit constraints as penalty terms
        std::vector<std::string> penalty_terms;
        for (size_t i = 0; i < constraints.size(); i++) {
            std::string term = "penalty_" + std::to_string(i);
            out << "    // constraint: " << emit_expr(constraints[i]->expr) << "\n";
            penalty_terms.push_back(term);
        }

        for (auto* d : directives) {
            if (d->kind == "minimize")
                out << "    return " << emit_expr(d->arg) << "\n";
            else if (d->kind == "maximize")
                out << "    return tf.neg(" << emit_expr(d->arg) << ")\n";
        }
        out << "  })\n";
        out << "}\n\n";
        out << "const optimizer = tf.train.adam(0.01)\n";
        out << "for (let i = 0; i < 2000; i++) {\n";
        out << "  optimizer.minimize(() => loss())\n";
        out << "}\n";
    } else {
        // ── MCMC mode ──
        std::string state_params;
        std::vector<std::string> state_names;
        std::vector<std::string> bijectors_list;

        for (auto* s : samples) {
            if (!state_params.empty()) state_params += ", ";
            state_params += s->name;
            state_names.push_back(s->name);
            bijectors_list.push_back(bijector_for(s->dist));
        }

        out << "// --- model ---\n";
        out << "const targetLogProb = ({ " << state_params << " }) => {\n";
        out << "  return tf.tidy(() => {\n";

        // Log-priors
        std::vector<std::string> lp_terms;
        for (auto* s : samples) {
            std::string term = "lp_" + s->name;
            bool needs_loop = !s->ranges.empty() &&
                              block_needs_loop(s->dist, nullptr, s->ranges);

            if (s->ranges.empty()) {
                // Scalar prior
                out << "    const " << term << " = " << emit_dist(s->dist)
                    << ".logProb(" << s->name << ")\n";
            } else if (needs_loop) {
                // Loop-based prior (rare — would be e.g. theta[j] ~ N(f(j), sigma))
                auto& r = s->ranges[0];
                out << "    let " << term << " = tf.scalar(0)\n";
                out << "    for (let " << r.var << " = " << emit_expr(r.lo)
                    << " - 1; " << r.var << " < " << emit_expr(r.hi) << "; " << r.var << "++) {\n";
                // In loop mode, plate_vars stays empty — indexing preserved
                out << "      " << term << " = tf.add(" << term << ", "
                    << emit_dist(s->dist) << ".logProb(" << s->name
                    << ".gather(" << r.var << ")))\n";
                out << "    }\n";
            } else {
                // Vectorized prior
                set_plate_context(s->ranges);
                out << "    const " << term << " = tf.sum(" << emit_dist(s->dist)
                    << ".logProb(" << s->name << "))\n";
                clear_plate_context();
            }
            lp_terms.push_back(term);
        }

        // Deterministic expressions
        for (auto* d : dets)
            out << "    const " << d->name << " = " << emit_expr(d->value) << "\n";

        // Log-likelihood for observations
        for (auto* o : observes) {
            std::string term = "lp_obs_" + o->name;
            bool needs_loop = !o->ranges.empty() &&
                              block_needs_loop(o->dist, o->observed, o->ranges);

            if (o->ranges.empty()) {
                // Non-plated observation
                out << "    const " << term << " = " << emit_dist(o->dist)
                    << ".logProb(" << emit_expr(o->observed) << ")\n";
            } else if (needs_loop) {
                // Loop-based observation (AR, changepoint, etc.)
                auto& r = o->ranges[0];
                out << "    let " << term << " = tf.scalar(0)\n";
                out << "    for (let " << r.var << " = " << emit_expr(r.lo)
                    << " - 1; " << r.var << " < " << emit_expr(r.hi) << "; " << r.var << "++) {\n";
                // Don't set plate_vars — preserve all indexing
                out << "      " << term << " = tf.add(" << term << ", "
                    << emit_dist(o->dist) << ".logProb(" << emit_expr(o->observed) << "))\n";
                out << "    }\n";
            } else {
                // Vectorized observation
                set_plate_context(o->ranges);
                out << "    const " << term << " = tf.sum(" << emit_dist(o->dist)
                    << ".logProb(" << emit_expr(o->observed) << "))\n";
                clear_plate_context();
            }
            lp_terms.push_back(term);
        }

        // Factor terms
        for (size_t i = 0; i < factors.size(); i++) {
            std::string term = "lp_factor_" + std::to_string(i);
            out << "    const " << term << " = " << emit_expr(factors[i]->expr) << "\n";
            lp_terms.push_back(term);
        }

        // Sum
        if (lp_terms.empty()) {
            out << "    return tf.scalar(0)\n";
        } else if (lp_terms.size() == 1) {
            out << "    return " << lp_terms[0] << "\n";
        } else {
            out << "    return tf.addN([";
            for (size_t i = 0; i < lp_terms.size(); i++) {
                if (i > 0) out << ", ";
                out << lp_terms[i];
            }
            out << "])\n";
        }

        out << "  })\n";
        out << "}\n\n";

        // ── Inference ──
        out << "// --- inference ---\n";
        out << "const kernel = new tfm.DualAveragingStepSizeAdaptation({\n";
        out << "  innerKernel: new tfm.TransformedTransitionKernel({\n";
        out << "    innerKernel: new tfm.NoUTurnSampler({\n";
        out << "      targetLogProbFn: (state) => targetLogProb({ ";
        for (size_t i = 0; i < state_names.size(); i++) {
            if (i > 0) out << ", ";
            out << state_names[i] << ": state[" << i << "]";
        }
        out << " }),\n";
        out << "      stepSize: 0.1\n";
        out << "    }),\n";
        out << "    bijectors: [";
        for (size_t i = 0; i < bijectors_list.size(); i++) {
            if (i > 0) out << ", ";
            out << bijectors_list[i];
        }
        out << "]\n";
        out << "  }),\n";
        out << "  numAdaptationSteps: 500\n";
        out << "})\n\n";

        out << "const { samples } = await tfm.sampleChain({\n";
        out << "  numResults: " << num_samples << ",\n";
        out << "  numBurninSteps: " << std::max(500, num_samples / 4) << ",\n";
        out << "  currentState: [";
        for (size_t i = 0; i < state_names.size(); i++) {
            if (i > 0) out << ", ";
            out << emit_initial_state(samples[i]);
        }
        out << "],\n";
        out << "  kernel\n";
        out << "})\n\n";

        out << "// --- results ---\n";
        for (size_t i = 0; i < state_names.size(); i++) {
            out << "console.log('" << state_names[i] << " mean:', tf.mean(samples["
                << i << "]).dataSync()[0])\n";
        }
    }

    return out.str();
}


// ─── Module mode: compile Block[] → TFP.js ES module ───

std::string compile_tfpjs_module(const std::vector<Block>& blocks) {
    std::ostringstream out;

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
            if constexpr (std::is_same_v<T, Sample>)    samples.push_back(&b);
            else if constexpr (std::is_same_v<T, Observe>)   observes.push_back(&b);
            else if constexpr (std::is_same_v<T, Det>)       dets.push_back(&b);
            else if constexpr (std::is_same_v<T, Constrain>) constraints.push_back(&b);
            else if constexpr (std::is_same_v<T, DataDecl>)  data_decls.push_back(&b);
            else if constexpr (std::is_same_v<T, Directive>) {
                directives.push_back(&b);
                if (b.kind == "sample" && b.arg) {
                    if (auto* lit = std::get_if<Lit>(b.arg.get()))
                        num_samples = static_cast<int>(lit->value);
                }
            }
            else if constexpr (std::is_same_v<T, Factor>)   factors.push_back(&b);
            else if constexpr (std::is_same_v<T, Declare>)  declares.push_back(&b);
            else if constexpr (std::is_same_v<T, FuncDef>)  funcdefs.push_back(&b);
        }, block);
    }

    bool is_optim = false;
    for (auto* d : directives) {
        if (d->kind == "minimize" || d->kind == "maximize" || d->kind == "satisfy")
            is_optim = true;
    }

    // Auto-detect unknown function calls (host-provided)
    std::set<std::string> funcdef_names;
    for (auto* fd : funcdefs) funcdef_names.insert(fd->name);
    auto ext_names = collect_unknown_calls(blocks, funcdef_names);
    bool has_ext = !ext_names.empty();

    // ── Preamble ──
    out << "import tf from '@tensorflow/tfjs'\n";
    out << "import tfp from 'tfpjs'\n";
    out << "const tfd = tfp.distributions\n";
    if (!is_optim) out << "const tfm = tfp.mcmc\n";
    out << "\n";

    // Polyfills (same as script mode)
    if (uses_sqdist(blocks)) {
        out << "function sqdist (a, b) {\n";
        out << "  const a2 = tf.sum(tf.mul(a, a), -1, true)\n";
        out << "  const b2 = tf.sum(tf.mul(b, b), -1, true)\n";
        out << "  return tf.add(tf.sub(a2, tf.mul(2, tf.dot(a, tf.transpose(b)))), tf.transpose(b2))\n";
        out << "}\n\n";
    }
    if (uses_dist(blocks, "Bin")) {
        out << "tfd.Binomial = class {\n";
        out << "  constructor ({ totalCount, probs }) { this.n = typeof totalCount === 'number' ? tf.scalar(totalCount) : totalCount; this.p = probs }\n";
        out << "  logProb (k) {\n";
        out << "    const kk = typeof k === 'number' ? tf.scalar(k) : k\n";
        out << "    const logC = tf.sub(tf.sub(tfp.math.logGamma(tf.add(this.n, 1)), tfp.math.logGamma(tf.add(kk, 1))), tfp.math.logGamma(tf.add(tf.sub(this.n, kk), 1)))\n";
        out << "    return tf.add(logC, tf.add(tf.mul(kk, tf.log(this.p)), tf.mul(tf.sub(this.n, kk), tf.log(tf.sub(tf.scalar(1), this.p)))))\n";
        out << "  }\n";
        out << "}\n\n";
    }
    if (uses_dist(blocks, "MvN")) {
        out << "tfd.MultivariateNormalTriL = class {\n";
        out << "  constructor ({ loc, scaleTril }) {\n";
        out << "    this._loc = typeof loc === 'number' ? tf.fill([scaleTril.shape[0]], loc) : (loc instanceof tf.Tensor ? loc : tf.tensor(loc))\n";
        out << "    this._L = scaleTril\n";
        out << "  }\n";
        out << "  logProb (x) {\n";
        out << "    const xx = x instanceof tf.Tensor ? x : tf.tensor(x)\n";
        out << "    const d = this._L.shape[0]\n";
        out << "    const diff = tf.sub(xx, this._loc).expandDims(1)\n";
        out << "    const solve = tfp.math.triangularSolve(this._L, diff)\n";
        out << "    const maha = tf.sum(tf.mul(solve, solve))\n";
        out << "    const diagVals = tf.linalg.bandPart(this._L, 0, 0).sum(-1)\n";
        out << "    const logDiag = tf.sum(tf.log(tf.abs(diagVals)))\n";
        out << "    return tf.mul(-0.5, tf.add(tf.add(tf.scalar(d * Math.log(2 * Math.PI)), tf.mul(2, logDiag)), maha))\n";
        out << "  }\n";
        out << "}\n\n";
    }
    if (uses_dist(blocks, "NegBin")) {
        out << "tfd.NegativeBinomial = class {\n";
        out << "  constructor ({ totalCount, probs }) { this.r = typeof totalCount === 'number' ? tf.scalar(totalCount) : totalCount; this.p = probs }\n";
        out << "  logProb (k) {\n";
        out << "    const kk = typeof k === 'number' ? tf.scalar(k) : k\n";
        out << "    const logC = tf.sub(tf.sub(tfp.math.logGamma(tf.add(kk, this.r)), tfp.math.logGamma(tf.add(kk, 1))), tfp.math.logGamma(this.r))\n";
        out << "    return tf.add(logC, tf.add(tf.mul(this.r, tf.log(this.p)), tf.mul(kk, tf.log(tf.sub(tf.scalar(1), this.p)))))\n";
        out << "  }\n";
        out << "}\n\n";
    }

    // Inline function definitions
    for (auto* fd : funcdefs) {
        out << "function " << fd->name << " (";
        for (size_t i = 0; i < fd->params.size(); i++) {
            if (i > 0) out << ", ";
            out << fd->params[i];
        }
        out << ") {\n";
        out << "  return " << emit_expr(fd->body) << "\n";
        out << "}\n\n";
    }

    if (is_optim) {
        // ── Optimization module mode ──
        out << "export function createOptimizer (data" << (has_ext ? ", ext = {}" : "") << ") {\n";
        if (!data_decls.empty()) {
            out << "  const { ";
            for (size_t i = 0; i < data_decls.size(); i++) {
                if (i > 0) out << ", ";
                out << data_decls[i]->name;
            }
            out << " } = data\n";
        }
        if (has_ext) {
            out << "  const { ";
            bool first = true;
            for (auto& name : ext_names) {
                if (!first) out << ", ";
                out << name;
                first = false;
            }
            out << " } = ext\n";
        }
        out << "\n";

        for (auto* d : declares) {
            if (!d->ranges.empty()) {
                auto& r = d->ranges[0];
                out << "  const " << d->name << "_raw = tf.variable(tf.fill(["
                    << emit_expr(r.hi) << "], 0.5))\n";
            } else {
                out << "  const " << d->name << "_raw = tf.variable(tf.scalar(0.5))\n";
            }
        }
        out << "\n";

        out << "  function loss () {\n";
        out << "    return tf.tidy(() => {\n";
        for (auto* d : declares) {
            if (d->bound_lo && d->bound_hi) {
                out << "      const " << d->name << " = tf.add(tf.mul(tf.sigmoid("
                    << d->name << "_raw), tf.sub("
                    << emit_expr(d->bound_hi) << ", " << emit_expr(d->bound_lo)
                    << ")), " << emit_expr(d->bound_lo) << ")\n";
            } else {
                out << "      const " << d->name << " = " << d->name << "_raw\n";
            }
        }
        for (auto* d : dets)
            out << "      const " << d->name << " = " << emit_expr(d->value) << "\n";
        for (auto* d : directives) {
            if (d->kind == "minimize")
                out << "      return " << emit_expr(d->arg) << "\n";
            else if (d->kind == "maximize")
                out << "      return tf.neg(" << emit_expr(d->arg) << ")\n";
        }
        out << "    })\n";
        out << "  }\n\n";

        // Collect variable names
        out << "  const variableNames = [";
        for (size_t i = 0; i < declares.size(); i++) {
            if (i > 0) out << ", ";
            out << "'" << declares[i]->name << "'";
        }
        out << "]\n";
        out << "  const variables = [";
        for (size_t i = 0; i < declares.size(); i++) {
            if (i > 0) out << ", ";
            out << declares[i]->name << "_raw";
        }
        out << "]\n\n";

        out << "  return { loss, variables, variableNames }\n";
        out << "}\n\n";

        out << "export async function runOptimization (data" << (has_ext ? ", ext = {}" : "") << ", options = {}) {\n";
        out << "  const model = createOptimizer(data" << (has_ext ? ", ext" : "") << ")\n";
        out << "  const lr = options.learningRate || 0.01\n";
        out << "  const steps = options.steps || 2000\n";
        out << "  const optimizer = tf.train.adam(lr)\n";
        out << "  for (let i = 0; i < steps; i++) {\n";
        out << "    optimizer.minimize(() => model.loss())\n";
        out << "  }\n";
        out << "  const result = {}\n";
        out << "  model.variableNames.forEach((name, i) => {\n";
        out << "    result[name] = model.variables[i].dataSync()[0]\n";
        out << "  })\n";
        out << "  return result\n";
        out << "}\n";

    } else {
        // ── MCMC module mode ──
        std::vector<std::string> state_names;
        std::vector<std::string> bijectors_list;

        for (auto* s : samples) {
            state_names.push_back(s->name);
            bijectors_list.push_back(bijector_for(s->dist));
        }

        out << "export function createModel (data" << (has_ext ? ", ext = {}" : "") << ") {\n";
        if (!data_decls.empty()) {
            out << "  const { ";
            for (size_t i = 0; i < data_decls.size(); i++) {
                if (i > 0) out << ", ";
                out << data_decls[i]->name;
            }
            out << " } = data\n";
        }
        if (has_ext) {
            out << "  const { ";
            bool first = true;
            for (auto& name : ext_names) {
                if (!first) out << ", ";
                out << name;
                first = false;
            }
            out << " } = ext\n";
        }
        out << "\n";

        // targetLogProb
        std::string state_params;
        for (auto* s : samples) {
            if (!state_params.empty()) state_params += ", ";
            state_params += s->name;
        }

        out << "  const targetLogProb = ({ " << state_params << " }) => {\n";
        out << "    return tf.tidy(() => {\n";

        // Log-priors
        std::vector<std::string> lp_terms;
        for (auto* s : samples) {
            std::string term = "lp_" + s->name;
            bool needs_loop = !s->ranges.empty() &&
                              block_needs_loop(s->dist, nullptr, s->ranges);

            if (s->ranges.empty()) {
                out << "      const " << term << " = " << emit_dist(s->dist)
                    << ".logProb(" << s->name << ")\n";
            } else if (needs_loop) {
                auto& r = s->ranges[0];
                out << "      let " << term << " = tf.scalar(0)\n";
                out << "      for (let " << r.var << " = " << emit_expr(r.lo)
                    << " - 1; " << r.var << " < " << emit_expr(r.hi) << "; " << r.var << "++) {\n";
                out << "        " << term << " = tf.add(" << term << ", "
                    << emit_dist(s->dist) << ".logProb(" << s->name
                    << ".gather(" << r.var << ")))\n";
                out << "      }\n";
            } else {
                set_plate_context(s->ranges);
                out << "      const " << term << " = tf.sum(" << emit_dist(s->dist)
                    << ".logProb(" << s->name << "))\n";
                clear_plate_context();
            }
            lp_terms.push_back(term);
        }

        // Deterministic expressions
        for (auto* d : dets)
            out << "      const " << d->name << " = " << emit_expr(d->value) << "\n";

        // Log-likelihood for observations
        for (auto* o : observes) {
            std::string term = "lp_obs_" + o->name;
            bool needs_loop = !o->ranges.empty() &&
                              block_needs_loop(o->dist, o->observed, o->ranges);

            if (o->ranges.empty()) {
                out << "      const " << term << " = " << emit_dist(o->dist)
                    << ".logProb(" << emit_expr(o->observed) << ")\n";
            } else if (needs_loop) {
                auto& r = o->ranges[0];
                out << "      let " << term << " = tf.scalar(0)\n";
                out << "      for (let " << r.var << " = " << emit_expr(r.lo)
                    << " - 1; " << r.var << " < " << emit_expr(r.hi) << "; " << r.var << "++) {\n";
                out << "        " << term << " = tf.add(" << term << ", "
                    << emit_dist(o->dist) << ".logProb(" << emit_expr(o->observed) << "))\n";
                out << "      }\n";
            } else {
                set_plate_context(o->ranges);
                out << "      const " << term << " = tf.sum(" << emit_dist(o->dist)
                    << ".logProb(" << emit_expr(o->observed) << "))\n";
                clear_plate_context();
            }
            lp_terms.push_back(term);
        }

        // Factor terms
        for (size_t i = 0; i < factors.size(); i++) {
            std::string term = "lp_factor_" + std::to_string(i);
            out << "      const " << term << " = " << emit_expr(factors[i]->expr) << "\n";
            lp_terms.push_back(term);
        }

        // Sum
        if (lp_terms.empty()) {
            out << "      return tf.scalar(0)\n";
        } else if (lp_terms.size() == 1) {
            out << "      return " << lp_terms[0] << "\n";
        } else {
            out << "      return tf.addN([";
            for (size_t i = 0; i < lp_terms.size(); i++) {
                if (i > 0) out << ", ";
                out << lp_terms[i];
            }
            out << "])\n";
        }

        out << "    })\n";
        out << "  }\n\n";

        // bijectors array
        out << "  const bijectors = [";
        for (size_t i = 0; i < bijectors_list.size(); i++) {
            if (i > 0) out << ", ";
            out << bijectors_list[i];
        }
        out << "]\n";

        // initialState array
        out << "  const initialState = [";
        for (size_t i = 0; i < samples.size(); i++) {
            if (i > 0) out << ", ";
            out << emit_initial_state(samples[i]);
        }
        out << "]\n";

        // paramNames array
        out << "  const paramNames = [";
        for (size_t i = 0; i < state_names.size(); i++) {
            if (i > 0) out << ", ";
            out << "'" << state_names[i] << "'";
        }
        out << "]\n\n";

        out << "  return { targetLogProb, paramNames, bijectors, initialState }\n";
        out << "}\n\n";

        // runInference
        out << "export async function runInference (data" << (has_ext ? ", ext = {}" : "") << ", options = {}) {\n";
        out << "  const model = createModel(data" << (has_ext ? ", ext" : "") << ")\n";
        out << "  const numResults = options.numResults || " << num_samples << "\n";
        out << "  const numBurninSteps = options.numBurninSteps || Math.max(500, Math.floor(numResults / 4))\n\n";

        out << "  const kernel = new tfm.DualAveragingStepSizeAdaptation({\n";
        out << "    innerKernel: new tfm.TransformedTransitionKernel({\n";
        out << "      innerKernel: new tfm.NoUTurnSampler({\n";
        out << "        targetLogProbFn: (state) => model.targetLogProb({ ";
        for (size_t i = 0; i < state_names.size(); i++) {
            if (i > 0) out << ", ";
            out << state_names[i] << ": state[" << i << "]";
        }
        out << " }),\n";
        out << "        stepSize: 0.1\n";
        out << "      }),\n";
        out << "      bijectors: model.bijectors\n";
        out << "    }),\n";
        out << "    numAdaptationSteps: Math.min(500, numBurninSteps)\n";
        out << "  })\n\n";

        out << "  const { samples } = await tfm.sampleChain({\n";
        out << "    numResults,\n";
        out << "    numBurninSteps,\n";
        out << "    currentState: model.initialState,\n";
        out << "    kernel\n";
        out << "  })\n\n";

        out << "  const result = {}\n";
        out << "  model.paramNames.forEach((name, i) => {\n";
        out << "    result[name] = { samples: samples[i], mean: tf.mean(samples[i]).dataSync()[0] }\n";
        out << "  })\n";
        out << "  return result\n";
        out << "}\n";
    }

    return out.str();
}

} // namespace statsim
