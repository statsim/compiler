#include "types.h"
#include <map>
#include <set>
#include <string>
#include <stdexcept>

namespace statsim {

// ─── Expression tree rewriting ───

static ExprPtr rewrite_expr(
    const ExprPtr& e,
    const std::map<std::string, ExprPtr>& subst,     // param → actual arg
    const std::map<std::string, std::string>& rename  // internal_var → prefixed_var
) {
    if (!e) return nullptr;

    return std::visit([&](const auto& node) -> ExprPtr {
        using T = std::decay_t<decltype(node)>;

        if constexpr (std::is_same_v<T, Ref>) {
            auto sit = subst.find(node.name);
            if (sit != subst.end()) return sit->second;
            auto rit = rename.find(node.name);
            if (rit != rename.end()) return std::make_shared<Expr>(Ref{rit->second});
            return std::make_shared<Expr>(Ref{node.name});
        }
        else if constexpr (std::is_same_v<T, Lit> || std::is_same_v<T, StrLit>) {
            return std::make_shared<Expr>(node);
        }
        else if constexpr (std::is_same_v<T, BinOp>) {
            return std::make_shared<Expr>(BinOp{
                node.op,
                rewrite_expr(node.lhs, subst, rename),
                rewrite_expr(node.rhs, subst, rename)
            });
        }
        else if constexpr (std::is_same_v<T, UnaryOp>) {
            return std::make_shared<Expr>(UnaryOp{
                node.op, rewrite_expr(node.operand, subst, rename)
            });
        }
        else if constexpr (std::is_same_v<T, Call>) {
            std::vector<ExprPtr> args;
            for (auto& a : node.args) args.push_back(rewrite_expr(a, subst, rename));
            return std::make_shared<Expr>(Call{node.name, std::move(args)});
        }
        else if constexpr (std::is_same_v<T, Index>) {
            std::vector<ExprPtr> indices;
            for (auto& idx : node.indices) indices.push_back(rewrite_expr(idx, subst, rename));
            return std::make_shared<Expr>(Index{
                rewrite_expr(node.target, subst, rename), std::move(indices)
            });
        }
        else if constexpr (std::is_same_v<T, Array>) {
            std::vector<ExprPtr> elems;
            for (auto& el : node.elements) elems.push_back(rewrite_expr(el, subst, rename));
            return std::make_shared<Expr>(Array{std::move(elems)});
        }
        else if constexpr (std::is_same_v<T, IfExpr>) {
            return std::make_shared<Expr>(IfExpr{
                rewrite_expr(node.cond, subst, rename),
                rewrite_expr(node.then_val, subst, rename),
                rewrite_expr(node.else_val, subst, rename)
            });
        }
        else if constexpr (std::is_same_v<T, Transpose>) {
            return std::make_shared<Expr>(Transpose{
                rewrite_expr(node.operand, subst, rename)
            });
        }
        return std::make_shared<Expr>(node);
    }, static_cast<const ExprNode&>(*e));
}

static DistCall rewrite_dist(
    const DistCall& dist,
    const std::map<std::string, ExprPtr>& subst,
    const std::map<std::string, std::string>& rename
) {
    DistCall result;
    result.name = dist.name;
    for (auto& a : dist.args) result.args.push_back(rewrite_expr(a, subst, rename));
    return result;
}

// ─── Expansion ───

std::vector<Block> expand(const std::vector<Block>& blocks) {
    // Pass 1: collect submodel definitions
    std::map<std::string, const SubmodelDef*> registry;
    for (auto& block : blocks) {
        if (auto* sd = std::get_if<SubmodelDef>(&block))
            registry[sd->name] = sd;
    }

    if (registry.empty()) return blocks;

    // Pass 2: expand invocations
    std::vector<Block> result;

    for (auto& block : blocks) {
        if (std::holds_alternative<SubmodelDef>(block)) continue;

        auto* sample = std::get_if<Sample>(&block);
        if (!sample || registry.find(sample->dist.name) == registry.end()) {
            result.push_back(block);
            continue;
        }

        // This Sample invokes a submodel
        const SubmodelDef& def = *registry.at(sample->dist.name);
        const std::string& caller = sample->name;

        if (sample->dist.args.size() != def.params.size()) {
            throw std::runtime_error(
                "Submodel '" + def.name + "' expects " +
                std::to_string(def.params.size()) + " args, got " +
                std::to_string(sample->dist.args.size()));
        }

        // Parameter substitution map
        std::map<std::string, ExprPtr> subst;
        for (size_t i = 0; i < def.params.size(); i++)
            subst[def.params[i]] = sample->dist.args[i];

        // Identify internal variable names
        std::set<std::string> internal_names;
        for (auto& bb : def.body) {
            std::visit([&](const auto& b) {
                using T = std::decay_t<decltype(b)>;
                if constexpr (std::is_same_v<T, Sample>) {
                    if (!b.name.empty()) internal_names.insert(b.name);
                } else if constexpr (std::is_same_v<T, Det>) {
                    internal_names.insert(b.name);
                }
            }, bb);
        }

        // Rename map: var → var_caller
        // When caller has plates, also add indexing: lambda → lambda_beta[d]
        std::map<std::string, std::string> rename;
        for (auto& iname : internal_names) {
            std::string new_name = iname + "_" + caller;
            rename[iname] = new_name;

            // Add indexed expression to subst for use in body expressions
            ExprPtr ref = std::make_shared<Expr>(Ref{new_name});
            if (!sample->ranges.empty()) {
                std::vector<ExprPtr> indices;
                for (auto& r : sample->ranges)
                    indices.push_back(std::make_shared<Expr>(Ref{r.var}));
                ref = std::make_shared<Expr>(Index{ref, std::move(indices)});
            }
            subst[iname] = ref;
        }

        // Expand each body line
        for (auto& bb : def.body) {
            std::visit([&](const auto& b) {
                using T = std::decay_t<decltype(b)>;

                if constexpr (std::is_same_v<T, Sample>) {
                    Sample expanded;
                    if (b.name.empty()) {
                        // Output line → becomes the caller's sample
                        expanded.name = caller;
                        expanded.trunc = sample->trunc;
                    } else {
                        expanded.name = rename.at(b.name);
                        expanded.trunc = b.trunc;
                    }
                    expanded.dist = rewrite_dist(b.dist, subst, rename);
                    // Caller's plates + body's own plates
                    expanded.ranges = sample->ranges;
                    for (auto& r : b.ranges) expanded.ranges.push_back(r);
                    result.push_back(std::move(expanded));
                }
                else if constexpr (std::is_same_v<T, Observe>) {
                    Observe expanded;
                    expanded.name = rename.count(b.name) ? rename.at(b.name) : b.name;
                    expanded.dist = rewrite_dist(b.dist, subst, rename);
                    expanded.observed = rewrite_expr(b.observed, subst, rename);
                    expanded.ranges = sample->ranges;
                    for (auto& r : b.ranges) expanded.ranges.push_back(r);
                    expanded.trunc = b.trunc;
                    result.push_back(std::move(expanded));
                }
                else if constexpr (std::is_same_v<T, Det>) {
                    Det expanded;
                    expanded.name = rename.at(b.name);
                    expanded.value = rewrite_expr(b.value, subst, rename);
                    result.push_back(std::move(expanded));
                }
                else if constexpr (std::is_same_v<T, Constrain>) {
                    Constrain expanded;
                    expanded.expr = rewrite_expr(b.expr, subst, rename);
                    result.push_back(std::move(expanded));
                }
            }, bb);
        }
    }

    return result;
}

} // namespace statsim
