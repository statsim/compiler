#include "types.h"
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <stdexcept>

namespace statsim {

// Collect all free names referenced in an expression (duplicated from classify.cpp
// for linkage simplicity — both are small)
static void collect_refs_ds(const ExprPtr& e, std::set<std::string>& out) {
    if (!e) return;
    std::visit([&](const auto& node) {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, Ref>) {
            out.insert(node.name);
        }
        else if constexpr (std::is_same_v<T, BinOp>) {
            collect_refs_ds(node.lhs, out);
            collect_refs_ds(node.rhs, out);
        }
        else if constexpr (std::is_same_v<T, UnaryOp>) {
            collect_refs_ds(node.operand, out);
        }
        else if constexpr (std::is_same_v<T, Call>) {
            for (auto& a : node.args) collect_refs_ds(a, out);
        }
        else if constexpr (std::is_same_v<T, Index>) {
            collect_refs_ds(node.target, out);
            for (auto& idx : node.indices) collect_refs_ds(idx, out);
        }
        else if constexpr (std::is_same_v<T, Array>) {
            for (auto& el : node.elements) collect_refs_ds(el, out);
        }
        else if constexpr (std::is_same_v<T, IfExpr>) {
            collect_refs_ds(node.cond, out);
            collect_refs_ds(node.then_val, out);
            collect_refs_ds(node.else_val, out);
        }
        else if constexpr (std::is_same_v<T, Transpose>) {
            collect_refs_ds(node.operand, out);
        }
    }, static_cast<const ExprNode&>(*e));
}

// Topological sort of deterministic expressions.
// Input: list of (name, expr) pairs.
// Output: same list reordered so each variable is defined before use.

std::vector<const Det*> topo_sort(const std::vector<const Det*>& dets) {
    // Build dependency graph
    std::map<std::string, const Det*> by_name;
    std::map<std::string, std::set<std::string>> deps;

    // Collect all det names
    std::set<std::string> det_names;
    for (auto* d : dets) {
        by_name[d->name] = d;
        det_names.insert(d->name);
    }

    // For each det, find which other dets it depends on
    for (auto* d : dets) {
        std::set<std::string> refs;
        collect_refs_ds(d->value, refs);
        std::set<std::string> local_deps;
        for (auto& r : refs) {
            if (det_names.count(r) && r != d->name) {
                local_deps.insert(r);
            }
        }
        deps[d->name] = local_deps;
    }

    // Kahn's algorithm
    std::vector<const Det*> sorted;
    std::set<std::string> visited;

    std::function<void(const std::string&)> visit = [&](const std::string& name) {
        if (visited.count(name)) return;
        visited.insert(name);
        for (auto& dep : deps[name]) {
            visit(dep);
        }
        if (by_name.count(name)) {
            sorted.push_back(by_name[name]);
        }
    };

    for (auto* d : dets) {
        visit(d->name);
    }

    return sorted;
}

} // namespace statsim
