#include "../types.h"
#include <functional>
#include <sstream>
#include <map>
#include <set>
#include <vector>
#include <stdexcept>

namespace statsim {

// From classify.cpp
enum class VarRole { Data, Parameter, TransformedParam, GeneratedQty };
struct ClassifiedModel {
    std::set<std::string> data_names;
    std::vector<const Sample*> parameters;
    std::vector<const Det*> transformed_params;
    std::vector<const Det*> generated_qtys;
    std::vector<const Observe*> observations;
    std::vector<const Constrain*> constraints;
    std::vector<const Factor*> factors;
    std::vector<const Declare*> declares;
};
ClassifiedModel classify(const std::vector<Block>& blocks);

// From dep_sort.cpp
std::vector<const Det*> topo_sort(const std::vector<const Det*>& dets);

// ─── Expression → Stan string ───

static std::string emit_expr(const Expr& e);

static std::string emit_expr(const ExprPtr& e) {
    if (!e) return "";
    return emit_expr(*e);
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
            if (node.name == "pi") return "pi()";
            if (node.name == "e") return "e()";
            if (node.name == "I") return "identity_matrix(N)";
            return node.name;
        }
        else if constexpr (std::is_same_v<T, BinOp>) {
            auto l = emit_expr(node.lhs);
            auto r = emit_expr(node.rhs);
            if (node.op == "^") return "pow(" + l + ", " + r + ")";
            if (node.op == "@") return l + " * " + r;  // matmul is * in Stan
            if (node.op == "&&") return l + " && " + r;
            if (node.op == "||") return l + " || " + r;
            // Prevent integer division: 1/30 → 1.0/30 in Stan
            if (node.op == "/") {
                auto* l_lit = std::get_if<Lit>(node.lhs.get());
                auto* r_lit = std::get_if<Lit>(node.rhs.get());
                bool l_int = l_lit && l_lit->value == static_cast<int>(l_lit->value);
                bool r_int = r_lit && r_lit->value == static_cast<int>(r_lit->value);
                if (l_int && r_int) return l + ".0 / " + r;
            }
            return l + " " + node.op + " " + r;
        }
        else if constexpr (std::is_same_v<T, UnaryOp>) {
            return node.op + emit_expr(node.operand);
        }
        else if constexpr (std::is_same_v<T, Call>) {
            static const std::map<std::string, std::string> fn_map = {
                {"exp", "exp"}, {"log", "log"}, {"sqrt", "sqrt"}, {"abs", "fabs"},
                {"sin", "sin"}, {"cos", "cos"}, {"tan", "tan"},
                {"expit", "inv_logit"}, {"logit", "logit"},
                {"softmax", "softmax"},
                {"sum", "sum"}, {"prod", "prod"}, {"mean", "mean"},
                {"diag", "diag_matrix"}, {"inv", "inverse"}, {"det", "determinant"},
                {"tr", "trace"}, {"dot", "dot_product"}, {"chol", "cholesky_decompose"},
                {"var", "variance"}, {"sd", "sd"},
                {"sqdist", "squared_distance"},
            };
            std::string args_str;
            for (size_t i = 0; i < node.args.size(); i++) {
                if (i > 0) args_str += ", ";
                args_str += emit_expr(node.args[i]);
            }
            auto it = fn_map.find(node.name);
            if (it != fn_map.end()) return it->second + "(" + args_str + ")";
            if (node.name == "outer") return emit_expr(node.args[0]) + " * " + emit_expr(node.args[1]) + "'";
            return node.name + "(" + args_str + ")";
        }
        else if constexpr (std::is_same_v<T, Index>) {
            auto target = emit_expr(node.target);
            std::string idx;
            for (size_t i = 0; i < node.indices.size(); i++) {
                if (i > 0) idx += ", ";
                idx += node.indices[i] ? emit_expr(node.indices[i]) : "";
            }
            return target + "[" + idx + "]";
        }
        else if constexpr (std::is_same_v<T, Array>) {
            std::string s = "{";
            for (size_t i = 0; i < node.elements.size(); i++) {
                if (i > 0) s += ", ";
                s += emit_expr(node.elements[i]);
            }
            return s + "}";  // Stan uses {} for array literals
        }
        else if constexpr (std::is_same_v<T, IfExpr>) {
            return "(" + emit_expr(node.cond) + " ? " +
                   emit_expr(node.then_val) + " : " +
                   emit_expr(node.else_val) + ")";
        }
        else if constexpr (std::is_same_v<T, Transpose>) {
            return emit_expr(node.operand) + "'";
        }
        return "/* unknown */";
    }, static_cast<const ExprNode&>(e));
}

// ─── Distribution → Stan distribution name + args ───

struct StanDist {
    std::string name;
    std::vector<std::string> param_exprs;  // filled at emit time
    std::string truncation;                 // T[lo,hi] suffix
};

static StanDist map_dist(const DistCall& dist, const std::optional<Truncation>& trunc) {
    static const std::map<std::string, std::string> name_map = {
        {"N", "normal"}, {"LogN", "lognormal"}, {"StudentT", "student_t"},
        {"Cauchy", "cauchy"}, {"Exp", "exponential"},
        {"Gamma", "gamma"}, {"InvGamma", "inv_gamma"}, {"Beta", "beta"},
        {"Uniform", "uniform"}, {"Laplace", "double_exponential"},
        {"Weibull", "weibull"}, {"VonMises", "von_mises"},
        {"MvN", "multi_normal"}, {"Dirichlet", "dirichlet"},
        {"LKJ", "lkj_corr"}, {"Wishart", "wishart"}, {"InvWishart", "inv_wishart"},
        {"Bernoulli", "bernoulli"}, {"Bin", "binomial"}, {"Poisson", "poisson"},
        {"NegBin", "neg_binomial"}, {"Categorical", "categorical"},
        {"Multinomial", "multinomial"}, {"DiscreteUniform", "uniform"},
    };

    StanDist sd;

    // Build param strings
    for (auto& a : dist.args) sd.param_exprs.push_back(emit_expr(a));

    // Special distributions
    if (dist.name == "HalfN") {
        sd.name = "normal";
        sd.param_exprs = {"0", emit_expr(dist.args[0])};
        sd.truncation = " T[0, ]";
        return sd;
    }
    if (dist.name == "HalfCauchy") {
        sd.name = "cauchy";
        sd.param_exprs = {"0", emit_expr(dist.args[0])};
        sd.truncation = " T[0, ]";
        return sd;
    }

    // Dirichlet: array literal {1,1,1} must become a vector in Stan
    if (dist.name == "Dirichlet" && !dist.args.empty()) {
        if (auto* arr = std::get_if<Array>(dist.args[0].get())) {
            std::string s = "[";
            for (size_t i = 0; i < arr->elements.size(); i++) {
                if (i > 0) s += ", ";
                auto val = emit_expr(arr->elements[i]);
                // Ensure float literals for type checking
                if (val.find('.') == std::string::npos && val.find('e') == std::string::npos)
                    val += ".0";
                s += val;
            }
            s += "]'";  // row_vector transposed → vector
            sd.param_exprs = {s};
        }
    }

    auto it = name_map.find(dist.name);
    if (it != name_map.end()) {
        sd.name = it->second;
    } else {
        sd.name = dist.name;  // pass through
    }

    // User-specified truncation
    if (trunc) {
        sd.truncation = " T[";
        sd.truncation += trunc->lo ? emit_expr(trunc->lo) : "";
        sd.truncation += ", ";
        sd.truncation += trunc->hi ? emit_expr(trunc->hi) : "";
        sd.truncation += "]";
    }

    return sd;
}

// ─── Infer Stan parameter bounds from distribution ───

static std::string infer_bounds(const DistCall& dist) {
    // Distributions with known support
    if (dist.name == "Beta") return "<lower=0, upper=1>";
    if (dist.name == "HalfN" || dist.name == "HalfCauchy" ||
        dist.name == "Exp" || dist.name == "Gamma" || dist.name == "InvGamma" ||
        dist.name == "LogN") return "<lower=0>";
    if (dist.name == "Uniform" && dist.args.size() >= 2) {
        return "<lower=" + emit_expr(dist.args[0]) + ", upper=" + emit_expr(dist.args[1]) + ">";
    }
    if (dist.name == "Dirichlet") return ""; // simplex type, not bounds
    return "";
}

// ─── Infer Stan type from distribution and ranges ───

static std::string infer_type(const Sample& s) {
    if (s.dist.name == "Dirichlet") return "simplex";
    if (s.dist.name == "MvN") return "vector";
    if (s.dist.name == "Bernoulli" || s.dist.name == "Bin" ||
        s.dist.name == "Poisson" || s.dist.name == "NegBin" ||
        s.dist.name == "Categorical" || s.dist.name == "DiscreteUniform") return "int";
    return "real";
}

// ─── Helper: is this a discrete distribution? ───

static bool is_discrete_dist(const std::string& name) {
    return name == "Bernoulli" || name == "Bin" || name == "Poisson" ||
           name == "NegBin" || name == "Categorical" || name == "DiscreteUniform" ||
           name == "Multinomial";
}

// ─── Helper: is this a vector distribution? ───

static bool is_vector_dist(const std::string& name) {
    return name == "MvN" || name == "Dirichlet" || name == "LKJ" ||
           name == "Wishart" || name == "InvWishart" || name == "Multinomial";
}

// ─── Helper: infer if expression is matrix-valued and extract dimension ───

enum class ExprType { Scalar, Vector, Matrix };

static ExprType infer_expr_type(const ExprPtr& e, std::string& dim) {
    if (!e) return ExprType::Scalar;
    return std::visit([&](const auto& node) -> ExprType {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, Ref>) {
            if (node.name == "I") {
                dim = "N";
                return ExprType::Matrix;
            }
            return ExprType::Scalar;
        }
        else if constexpr (std::is_same_v<T, Call>) {
            // Matrix-producing functions
            if (node.name == "sqdist" || node.name == "outer") {
                if (!node.args.empty()) {
                    // Try to get dimension from arg
                }
                return ExprType::Matrix;
            }
            if (node.name == "diag" || node.name == "inv" || node.name == "chol") {
                std::string d;
                infer_expr_type(node.args.empty() ? nullptr : node.args[0], d);
                if (!d.empty()) dim = d;
                return ExprType::Matrix;
            }
            return ExprType::Scalar;
        }
        else if constexpr (std::is_same_v<T, BinOp>) {
            std::string ld, rd;
            auto lt = infer_expr_type(node.lhs, ld);
            auto rt = infer_expr_type(node.rhs, rd);
            if (lt == ExprType::Matrix || rt == ExprType::Matrix) {
                if (!ld.empty()) dim = ld;
                else if (!rd.empty()) dim = rd;
                return ExprType::Matrix;
            }
            if (lt == ExprType::Vector || rt == ExprType::Vector)
                return ExprType::Vector;
            return ExprType::Scalar;
        }
        else if constexpr (std::is_same_v<T, UnaryOp>) {
            return infer_expr_type(node.operand, dim);
        }
        return ExprType::Scalar;
    }, static_cast<const ExprNode&>(*e));
}

// ─── Helper: collect range bound names from all ranges ───

static void collect_range_bounds(const std::vector<Range>& ranges,
                                  const std::set<std::string>& data_names,
                                  std::set<std::string>& out) {
    for (auto& r : ranges) {
        if (r.hi) {
            if (auto* ref = std::get_if<Ref>(r.hi.get())) {
                if (data_names.count(ref->name)) out.insert(ref->name);
            }
        }
    }
}

// ─── Compile Block[] → Stan code string ───

std::string compile_stan(const std::vector<Block>& blocks) {
    auto model = classify(blocks);
    auto sorted_tp = topo_sort(model.transformed_params);
    auto sorted_gq = topo_sort(model.generated_qtys);

    // Check for optimization directives (Stan doesn't support these)
    bool has_optim = false;
    for (auto& block : blocks) {
        if (auto* d = std::get_if<Directive>(&block)) {
            if (d->kind == "minimize" || d->kind == "maximize" || d->kind == "satisfy")
                has_optim = true;
        }
    }
    if (has_optim) {
        return "// ERROR: This model uses optimization directives (minimize/maximize/satisfy)\n"
               "// which are not supported by Stan. Use the Z3 or TFP.js backend instead.\n";
    }

    // Separate continuous and discrete parameters
    std::vector<const Sample*> continuous_params;
    std::vector<const Sample*> discrete_params;
    for (auto* s : model.parameters) {
        if (is_discrete_dist(s->dist.name)) {
            discrete_params.push_back(s);
        } else {
            continuous_params.push_back(s);
        }
    }

    std::ostringstream out;

    // ── Infer data types ──
    // 1. Range bounds → int<lower=1>
    // 2. Observed value of discrete dist → int (or int array)
    // 3. Observed value of vector dist → vector
    // 4. Used as totalCount (arg 0 of Bin/NegBin) → int
    // 5. Observed in plated continuous dist → real array or vector
    // 6. Default → real

    std::set<std::string> int_data;      // data names that should be int
    std::set<std::string> range_bounds;   // data names used as range bounds
    std::set<std::string> vector_data;    // data names that should be vectors
    std::map<std::string, std::string> array_sizes;  // data name → size expr for arrays

    // Collect range bounds
    for (auto* s : model.parameters)
        collect_range_bounds(s->ranges, model.data_names, range_bounds);
    for (auto* o : model.observations)
        collect_range_bounds(o->ranges, model.data_names, range_bounds);

    // Analyze observations for data types
    for (auto* o : model.observations) {
        // Get the observed data variable name
        std::string obs_name;
        if (auto* ref = std::get_if<Ref>(o->observed.get())) {
            obs_name = ref->name;
        } else if (auto* idx = std::get_if<Index>(o->observed.get())) {
            if (auto* ref = std::get_if<Ref>(idx->target.get()))
                obs_name = ref->name;
        }

        if (!obs_name.empty() && model.data_names.count(obs_name)) {
            if (is_discrete_dist(o->dist.name)) {
                int_data.insert(obs_name);
            }
            if (is_vector_dist(o->dist.name)) {
                vector_data.insert(obs_name);
            }
            // Track array sizes from ranges
            if (!o->ranges.empty()) {
                if (auto* ref = std::get_if<Ref>(o->ranges[0].hi.get()))
                    array_sizes[obs_name] = ref->name;
            }
        }

        // Check dist args for int data (e.g., totalCount in Bin)
        if ((o->dist.name == "Bin" || o->dist.name == "NegBin") && !o->dist.args.empty()) {
            if (auto* ref = std::get_if<Ref>(o->dist.args[0].get())) {
                if (model.data_names.count(ref->name))
                    int_data.insert(ref->name);
            }
        }
    }

    // Detect data variables used as sizes/dimensions → should be int
    // Walk all expressions for identity_matrix(N), rep_vector(x, N), etc.
    std::function<void(const ExprPtr&)> find_size_data;
    find_size_data = [&](const ExprPtr& e) {
        if (!e) return;
        std::visit([&](const auto& node) {
            using T = std::decay_t<decltype(node)>;
            if constexpr (std::is_same_v<T, Call>) {
                // Functions where arguments are sizes/counts → int
                if (node.name == "zeros" || node.name == "ones" || node.name == "eye") {
                    for (auto& a : node.args) {
                        if (auto* ref = std::get_if<Ref>(a.get()))
                            if (model.data_names.count(ref->name))
                                int_data.insert(ref->name);
                    }
                }
                for (auto& a : node.args) find_size_data(a);
            }
            else if constexpr (std::is_same_v<T, BinOp>) {
                find_size_data(node.lhs);
                find_size_data(node.rhs);
            }
            else if constexpr (std::is_same_v<T, UnaryOp>) {
                find_size_data(node.operand);
            }
            else if constexpr (std::is_same_v<T, IfExpr>) {
                find_size_data(node.cond);
                find_size_data(node.then_val);
                find_size_data(node.else_val);
            }
            else if constexpr (std::is_same_v<T, Index>) {
                find_size_data(node.target);
                for (auto& idx : node.indices) find_size_data(idx);
            }
            else if constexpr (std::is_same_v<T, Transpose>) {
                find_size_data(node.operand);
            }
            else if constexpr (std::is_same_v<T, Array>) {
                for (auto& el : node.elements) find_size_data(el);
            }
        }, static_cast<const ExprNode&>(*e));
    };
    // Check Ref nodes used as arg to I (identity_matrix) — "I" in .sm becomes identity_matrix(N)
    // The Ref "I" is a special constant, but N inside it is the dimension
    // Actually, "I" is just `Ref{I}` which emits as `identity_matrix(N)` — the N is hardcoded.
    // We need to find "I" usages and mark the data var used for the dimension.
    // Better approach: walk transformed params for data refs used multiplicatively with I
    for (auto* d : sorted_tp) find_size_data(d->value);
    for (auto* d : sorted_gq) find_size_data(d->value);

    // Detect indexed data variables: data[plate_var] → needs array/vector type
    // Also detect data in vector functions (sqdist, dot, outer)
    std::set<std::string> indexed_data;   // data names that are indexed
    std::map<std::string, std::string> indexed_data_sizes;

    // Recursive expression walker
    std::function<void(const ExprPtr&, const std::set<std::string>&)> find_indexed_data;
    find_indexed_data = [&](const ExprPtr& e, const std::set<std::string>& plate_vars) {
        if (!e) return;
        std::visit([&](const auto& node) {
            using T = std::decay_t<decltype(node)>;
            if constexpr (std::is_same_v<T, Index>) {
                // Check if target is a data ref being indexed by a plate var
                if (auto* ref = std::get_if<Ref>(node.target.get())) {
                    if (model.data_names.count(ref->name) && node.indices.size() == 1) {
                        if (node.indices[0]) {
                            // Check if index involves a plate variable
                            std::set<std::string> idx_refs;
                            // Simple: walk index for plate var refs
                            auto has_plate = [&](const ExprPtr& idx, auto& self) -> bool {
                                if (!idx) return false;
                                if (auto* r = std::get_if<Ref>(idx.get()))
                                    return plate_vars.count(r->name) > 0;
                                if (auto* b = std::get_if<BinOp>(idx.get()))
                                    return self(b->lhs, self) || self(b->rhs, self);
                                return false;
                            };
                            if (has_plate(node.indices[0], has_plate)) {
                                indexed_data.insert(ref->name);
                            }
                        }
                    }
                }
                find_indexed_data(node.target, plate_vars);
                for (auto& idx : node.indices)
                    find_indexed_data(idx, plate_vars);
            }
            else if constexpr (std::is_same_v<T, Call>) {
                // Vector functions: args that are data → vectors
                if (node.name == "sqdist" || node.name == "dot" || node.name == "outer") {
                    for (auto& arg : node.args) {
                        if (auto* ref = std::get_if<Ref>(arg.get())) {
                            if (model.data_names.count(ref->name))
                                vector_data.insert(ref->name);
                        }
                    }
                }
                for (auto& a : node.args) find_indexed_data(a, plate_vars);
            }
            else if constexpr (std::is_same_v<T, BinOp>) {
                find_indexed_data(node.lhs, plate_vars);
                find_indexed_data(node.rhs, plate_vars);
            }
            else if constexpr (std::is_same_v<T, UnaryOp>) {
                find_indexed_data(node.operand, plate_vars);
            }
            else if constexpr (std::is_same_v<T, IfExpr>) {
                find_indexed_data(node.cond, plate_vars);
                find_indexed_data(node.then_val, plate_vars);
                find_indexed_data(node.else_val, plate_vars);
            }
            else if constexpr (std::is_same_v<T, Transpose>) {
                find_indexed_data(node.operand, plate_vars);
            }
            else if constexpr (std::is_same_v<T, Array>) {
                for (auto& el : node.elements) find_indexed_data(el, plate_vars);
            }
        }, static_cast<const ExprNode&>(*e));
    };

    // Walk observation dist args and observed exprs for indexed data
    for (auto* o : model.observations) {
        std::set<std::string> pvars;
        for (auto& r : o->ranges) pvars.insert(r.var);
        for (auto& a : o->dist.args) find_indexed_data(a, pvars);
        find_indexed_data(o->observed, pvars);

        // Track indexed data sizes from observation ranges
        if (!o->ranges.empty()) {
            for (auto& name : indexed_data) {
                if (!indexed_data_sizes.count(name)) {
                    if (auto* ref = std::get_if<Ref>(o->ranges[0].hi.get()))
                        indexed_data_sizes[name] = ref->name;
                }
            }
        }

        // Also check: vector distribution observations without ranges
        if (o->ranges.empty() && is_vector_dist(o->dist.name)) {
            for (auto& arg : o->dist.args) {
                if (auto* ref = std::get_if<Ref>(arg.get())) {
                    if (model.data_names.count(ref->name))
                        vector_data.insert(ref->name);
                }
            }
        }
    }

    // Walk sample dist args for indexed data
    for (auto* s : model.parameters) {
        std::set<std::string> pvars;
        for (auto& r : s->ranges) pvars.insert(r.var);
        for (auto& a : s->dist.args) find_indexed_data(a, pvars);
    }

    // Walk transformed params and generated quantities
    for (auto* d : sorted_tp) find_indexed_data(d->value, {});
    for (auto* d : sorted_gq) find_indexed_data(d->value, {});

    // Promote dimension variables to int: if a data var is used as a vector
    // or indexed_data dimension, it must be int
    for (auto& [name, dim] : array_sizes) {
        if (model.data_names.count(dim) && !range_bounds.count(dim))
            int_data.insert(dim);
    }
    for (auto& [name, dim] : indexed_data_sizes) {
        if (model.data_names.count(dim) && !range_bounds.count(dim))
            int_data.insert(dim);
    }
    // Promote data vars used as vector dimensions to int
    // For vector_data and indexed_data, compute the dimension they'll use and promote it
    for (auto& name : vector_data) {
        std::string dim;
        if (!range_bounds.empty()) dim = *range_bounds.begin();
        else dim = "N";
        if (model.data_names.count(dim) && !range_bounds.count(dim))
            int_data.insert(dim);
    }
    for (auto& name : indexed_data) {
        std::string dim;
        if (indexed_data_sizes.count(name))
            dim = indexed_data_sizes[name];
        else if (!range_bounds.empty())
            dim = *range_bounds.begin();
        else dim = "N";
        if (model.data_names.count(dim) && !range_bounds.count(dim))
            int_data.insert(dim);
    }

    // ── functions block (FuncDef) ──
    std::vector<const FuncDef*> funcdefs;
    for (auto& block : blocks) {
        if (auto* fd = std::get_if<FuncDef>(&block))
            funcdefs.push_back(fd);
    }
    if (!funcdefs.empty()) {
        out << "functions {\n";
        for (auto* fd : funcdefs) {
            out << "  real " << fd->name << "(";
            for (size_t i = 0; i < fd->params.size(); i++) {
                if (i > 0) out << ", ";
                out << "real " << fd->params[i];
            }
            out << ") {\n";
            out << "    return " << emit_expr(fd->body) << ";\n";
            out << "  }\n";
        }
        out << "}\n";
    }

    // ── data block ──
    out << "data {\n";
    std::set<std::string> emitted_data;

    // First: range bounds as int
    for (auto& name : range_bounds) {
        out << "  int<lower=1> " << name << ";\n";
        emitted_data.insert(name);
    }

    // Second: remaining data with inferred types
    for (auto& name : model.data_names) {
        if (emitted_data.count(name)) continue;

        if (int_data.count(name)) {
            // Check if it's an array
            if (array_sizes.count(name)) {
                out << "  array[" << array_sizes[name] << "] int " << name << ";\n";
            } else {
                out << "  int " << name << ";\n";
            }
        } else if (vector_data.count(name)) {
            // Find dimension — use N or first available range bound
            std::string dim = "N";
            if (!range_bounds.empty()) dim = *range_bounds.begin();
            out << "  vector[" << dim << "] " << name << ";\n";
        } else if (indexed_data.count(name)) {
            // Data variable that is indexed by a plate variable → vector
            std::string dim = "N";
            if (indexed_data_sizes.count(name))
                dim = indexed_data_sizes[name];
            else if (!range_bounds.empty())
                dim = *range_bounds.begin();
            out << "  vector[" << dim << "] " << name << ";\n";
        } else if (array_sizes.count(name)) {
            // Continuous array data
            out << "  vector[" << array_sizes[name] << "] " << name << ";\n";
        } else {
            out << "  real " << name << ";\n";
        }
        emitted_data.insert(name);
    }
    out << "}\n\n";

    // ── parameters block (continuous only) ──
    out << "parameters {\n";
    for (auto* s : continuous_params) {
        auto type = infer_type(*s);
        auto bounds = infer_bounds(s->dist);

        if (type == "simplex") {
            std::string dim = "K";
            if (!s->dist.args.empty()) {
                if (auto* arr = std::get_if<Array>(s->dist.args[0].get()))
                    dim = std::to_string(arr->elements.size());
                else
                    dim = emit_expr(s->dist.args[0]);
            }
            out << "  simplex[" << dim << "] " << s->name << ";\n";
        } else if (!s->ranges.empty()) {
            auto& r = s->ranges[0];
            std::string size = emit_expr(r.hi);
            if (type == "vector")
                out << "  " << type << "[" << size << "] " << s->name << ";\n";
            else
                out << "  array[" << size << "] " << type << bounds << " " << s->name << ";\n";
        } else {
            out << "  " << type << bounds << " " << s->name << ";\n";
        }
    }
    out << "}\n\n";

    // ── transformed parameters block ──
    if (!sorted_tp.empty()) {
        out << "transformed parameters {\n";
        for (auto* d : sorted_tp) {
            std::string dim;
            auto etype = infer_expr_type(d->value, dim);
            if (etype == ExprType::Matrix) {
                if (dim.empty()) dim = "N";
                out << "  matrix[" << dim << ", " << dim << "] " << d->name
                    << " = " << emit_expr(d->value) << ";\n";
            } else {
                out << "  real " << d->name << " = " << emit_expr(d->value) << ";\n";
            }
        }
        out << "}\n\n";
    }

    // ── model block ──
    out << "model {\n";

    // Discrete parameters: marginalize out via log_sum_exp
    if (!discrete_params.empty()) {
        out << "  // NOTE: Stan cannot sample discrete parameters with HMC.\n";
        out << "  // The following discrete parameters are marginalized out.\n";
        for (auto* s : discrete_params) {
            auto sd = map_dist(s->dist, s->trunc);
            std::string args;
            for (size_t i = 0; i < sd.param_exprs.size(); i++) {
                if (i > 0) args += ", ";
                args += sd.param_exprs[i];
            }
            // Emit marginalization loop
            // For DiscreteUniform(lo, hi): sum over all values
            if (s->dist.name == "DiscreteUniform" && s->dist.args.size() >= 2) {
                std::string lo_s = emit_expr(s->dist.args[0]);
                std::string hi_s = emit_expr(s->dist.args[1]);
                out << "  {\n";
                out << "    vector[" << hi_s << " - " << lo_s << " + 1] lps_" << s->name << ";\n";
                out << "    for (" << s->name << " in " << lo_s << ":" << hi_s << ") {\n";
                out << "      real ll = 0;\n";
                // Find observations that reference this parameter
                for (auto* o : model.observations) {
                    auto osd = map_dist(o->dist, o->trunc);
                    std::string oargs;
                    for (size_t i = 0; i < osd.param_exprs.size(); i++) {
                        if (i > 0) oargs += ", ";
                        oargs += osd.param_exprs[i];
                    }
                    if (!o->ranges.empty()) {
                        auto& r = o->ranges[0];
                        out << "      for (" << r.var << " in " << emit_expr(r.lo) << ":" << emit_expr(r.hi) << ")\n";
                        out << "        ll += " << osd.name << "_lpmf(" << emit_expr(o->observed)
                            << " | " << oargs << ");\n";
                    } else {
                        out << "      ll += " << osd.name << "_lpdf(" << emit_expr(o->observed)
                            << " | " << oargs << ");\n";
                    }
                }
                out << "      lps_" << s->name << "[" << s->name << " - " << lo_s << " + 1] = ll;\n";
                out << "    }\n";
                out << "    target += log_sum_exp(lps_" << s->name << ");\n";
                out << "  }\n";
            }
        }
    }

    // Continuous priors
    for (auto* s : continuous_params) {
        auto sd = map_dist(s->dist, s->trunc);
        std::string args;
        for (size_t i = 0; i < sd.param_exprs.size(); i++) {
            if (i > 0) args += ", ";
            args += sd.param_exprs[i];
        }

        if (!s->ranges.empty()) {
            auto& r = s->ranges[0];
            out << "  for (" << r.var << " in " << emit_expr(r.lo) << ":" << emit_expr(r.hi) << ")\n";
            out << "    " << s->name << "[" << r.var << "] ~ " << sd.name << "(" << args << ")" << sd.truncation << ";\n";
        } else {
            out << "  " << s->name << " ~ " << sd.name << "(" << args << ")" << sd.truncation << ";\n";
        }
    }

    // Observations (only if not already handled by discrete marginalization)
    if (discrete_params.empty()) {
        for (auto* o : model.observations) {
            // Special: Mix distribution → log_sum_exp in Stan
            if (o->dist.name == "Mix" && o->dist.args.size() >= 2) {
                std::string weights = emit_expr(o->dist.args[0]);
                // Extract component distribution info from the Call node
                std::string comp_dist_name = "normal";
                std::vector<std::string> comp_args;
                if (auto* call = std::get_if<Call>(o->dist.args[1].get())) {
                    auto comp_sd = map_dist({call->name, call->args}, std::nullopt);
                    comp_dist_name = comp_sd.name;
                    comp_args = comp_sd.param_exprs;
                }

                if (!o->ranges.empty()) {
                    auto& r = o->ranges[0];
                    out << "  for (" << r.var << " in " << emit_expr(r.lo) << ":" << emit_expr(r.hi) << ") {\n";
                    out << "    vector[num_elements(" << weights << ")] lps;\n";
                    out << "    for (k in 1:num_elements(" << weights << "))\n";
                    out << "      lps[k] = log(" << weights << "[k]) + " << comp_dist_name << "_lpdf("
                        << emit_expr(o->observed) << " | ";
                    // Emit component args with [k] indexing
                    for (size_t i = 0; i < comp_args.size(); i++) {
                        if (i > 0) out << ", ";
                        out << comp_args[i] << "[k]";
                    }
                    out << ");\n";
                    out << "    target += log_sum_exp(lps);\n";
                    out << "  }\n";
                } else {
                    out << "  // TODO: Mix() for non-plated observation\n";
                }
                continue;
            }

            // Special: MvN with scalar mean → rep_vector
            auto sd = map_dist(o->dist, o->trunc);
            if (o->dist.name == "MvN" && !o->dist.args.empty()) {
                // Check if first arg (mean) is a scalar literal 0
                if (auto* lit = std::get_if<Lit>(o->dist.args[0].get())) {
                    sd.param_exprs[0] = "rep_vector(" + std::to_string((int)lit->value) + ", rows(" + sd.param_exprs[1] + "))";
                }
            }

            std::string args;
            for (size_t i = 0; i < sd.param_exprs.size(); i++) {
                if (i > 0) args += ", ";
                args += sd.param_exprs[i];
            }

            if (!o->ranges.empty()) {
                auto& r = o->ranges[0];
                out << "  for (" << r.var << " in " << emit_expr(r.lo) << ":" << emit_expr(r.hi) << ")\n";
                out << "    " << emit_expr(o->observed) << " ~ " << sd.name << "(" << args << ")" << sd.truncation << ";\n";
            } else {
                out << "  " << emit_expr(o->observed) << " ~ " << sd.name << "(" << args << ")" << sd.truncation << ";\n";
            }
        }
    }

    // Factor terms
    for (auto* f : model.factors) {
        out << "  target += " << emit_expr(f->expr) << ";\n";
    }

    // Constraints
    for (auto* c : model.constraints) {
        out << "  // constraint: " << emit_expr(c->expr) << "\n";
    }

    out << "}\n\n";

    // ── generated quantities block ──
    if (!sorted_gq.empty()) {
        out << "generated quantities {\n";
        for (auto* d : sorted_gq) {
            out << "  real " << d->name << " = " << emit_expr(d->value) << ";\n";
        }
        out << "}\n";
    }

    return out.str();
}

} // namespace statsim
