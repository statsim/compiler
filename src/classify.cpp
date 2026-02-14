#include "types.h"
#include <set>
#include <string>
#include <vector>

namespace statsim {

// Stan requires variables sorted into blocks:
//   data          — externally provided (data declarations, observed values)
//   parameters    — sampled variables (priors)
//   transformed parameters — deterministic expressions that depend on parameters
//   model         — sampling statements and log-prob contributions
//   generated quantities   — deterministic expressions for output only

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

// Collect all free names referenced in an expression
static void collect_refs(const ExprPtr& e, std::set<std::string>& out) {
    if (!e) return;
    std::visit([&](const auto& node) {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, Ref>) {
            out.insert(node.name);
        }
        else if constexpr (std::is_same_v<T, BinOp>) {
            collect_refs(node.lhs, out);
            collect_refs(node.rhs, out);
        }
        else if constexpr (std::is_same_v<T, UnaryOp>) {
            collect_refs(node.operand, out);
        }
        else if constexpr (std::is_same_v<T, Call>) {
            for (auto& a : node.args) collect_refs(a, out);
        }
        else if constexpr (std::is_same_v<T, Index>) {
            collect_refs(node.target, out);
            for (auto& idx : node.indices) collect_refs(idx, out);
        }
        else if constexpr (std::is_same_v<T, Array>) {
            for (auto& el : node.elements) collect_refs(el, out);
        }
        else if constexpr (std::is_same_v<T, IfExpr>) {
            collect_refs(node.cond, out);
            collect_refs(node.then_val, out);
            collect_refs(node.else_val, out);
        }
        else if constexpr (std::is_same_v<T, Transpose>) {
            collect_refs(node.operand, out);
        }
    }, static_cast<const ExprNode&>(*e));
}

static void collect_dist_refs(const DistCall& dist, std::set<std::string>& out) {
    for (auto& a : dist.args) collect_refs(a, out);
}

ClassifiedModel classify(const std::vector<Block>& blocks) {
    ClassifiedModel model;

    // First pass: identify known names (params, dets, plate vars, built-ins)
    std::set<std::string> param_names;
    std::set<std::string> det_names;
    std::set<std::string> plate_vars;
    std::set<std::string> builtins = {"pi", "e", "I", "if"};

    // Collect all plate variable names
    auto collect_plate_vars = [&](const std::vector<Range>& ranges) {
        for (auto& r : ranges) plate_vars.insert(r.var);
    };

    for (auto& block : blocks) {
        std::visit([&](const auto& b) {
            using T = std::decay_t<decltype(b)>;
            if constexpr (std::is_same_v<T, DataDecl>) {
                model.data_names.insert(b.name);
            }
            else if constexpr (std::is_same_v<T, Sample>) {
                param_names.insert(b.name);
                collect_plate_vars(b.ranges);
            }
            else if constexpr (std::is_same_v<T, Observe>) {
                collect_plate_vars(b.ranges);
            }
            else if constexpr (std::is_same_v<T, Det>) {
                det_names.insert(b.name);
            }
            else if constexpr (std::is_same_v<T, Declare>) {
                collect_plate_vars(b.ranges);
            }
        }, block);
    }

    // Infer additional data names: any undefined name referenced in model
    auto is_known = [&](const std::string& name) {
        return param_names.count(name) || det_names.count(name) ||
               plate_vars.count(name) || builtins.count(name) ||
               model.data_names.count(name);
    };

    // Collect all references from all blocks
    for (auto& block : blocks) {
        std::visit([&](const auto& b) {
            using T = std::decay_t<decltype(b)>;
            std::set<std::string> refs;
            if constexpr (std::is_same_v<T, Sample>) {
                collect_dist_refs(b.dist, refs);
            }
            else if constexpr (std::is_same_v<T, Observe>) {
                collect_dist_refs(b.dist, refs);
                collect_refs(b.observed, refs);
            }
            else if constexpr (std::is_same_v<T, Det>) {
                collect_refs(b.value, refs);
            }
            else if constexpr (std::is_same_v<T, Constrain>) {
                collect_refs(b.expr, refs);
            }
            for (auto& r : refs) {
                if (!is_known(r)) model.data_names.insert(r);
            }
        }, block);
    }

    // Second pass: classify deterministic variables
    // If a det depends on parameters → transformed parameter
    // If it only depends on data → skip (could be data transform)
    // If it depends on parameters but not used in model → generated quantity

    // For simplicity: any det that references a parameter is a transformed_param
    // Others go to generated quantities (but most will be transformed params)

    for (auto& block : blocks) {
        std::visit([&](const auto& b) {
            using T = std::decay_t<decltype(b)>;
            if constexpr (std::is_same_v<T, Sample>) {
                model.parameters.push_back(&b);
            }
            else if constexpr (std::is_same_v<T, Observe>) {
                model.observations.push_back(&b);
            }
            else if constexpr (std::is_same_v<T, Det>) {
                std::set<std::string> refs;
                collect_refs(b.value, refs);
                bool depends_on_param = false;
                for (auto& r : refs) {
                    if (param_names.count(r)) { depends_on_param = true; break; }
                }
                if (depends_on_param) {
                    model.transformed_params.push_back(&b);
                } else {
                    // Data-only transform — put in transformed data or generated quantities
                    model.generated_qtys.push_back(&b);
                }
            }
            else if constexpr (std::is_same_v<T, Constrain>) {
                model.constraints.push_back(&b);
            }
            else if constexpr (std::is_same_v<T, Factor>) {
                model.factors.push_back(&b);
            }
            else if constexpr (std::is_same_v<T, Declare>) {
                model.declares.push_back(&b);
            }
        }, block);
    }

    return model;
}

} // namespace statsim
