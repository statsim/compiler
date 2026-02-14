#include "types.h"
#include <set>
#include <stdexcept>

namespace statsim {

// Backend implementations (script mode — existing)
std::string compile_tfpjs(const std::vector<Block>& blocks);
std::string compile_stan(const std::vector<Block>& blocks);
std::string compile_z3(const std::vector<Block>& blocks);
std::string compile_pymc(const std::vector<Block>& blocks);

// Backend implementations (module mode — new)
std::string compile_tfpjs_module(const std::vector<Block>& blocks);
std::string compile_pymc_module(const std::vector<Block>& blocks);

// Guard: reject unexpanded submodels
static void check_expanded(const std::vector<Block>& blocks) {
    for (auto& block : blocks) {
        if (std::holds_alternative<SubmodelDef>(block))
            throw std::runtime_error("Blocks contain unexpanded submodels — call expand() before compile()");
    }
}

// Extract metadata from blocks
static CompileResult extract_metadata(const std::vector<Block>& blocks) {
    CompileResult result;
    std::set<std::string> data_set, param_set, all_defined;

    for (auto& block : blocks) {
        std::visit([&](const auto& b) {
            using T = std::decay_t<decltype(b)>;
            if constexpr (std::is_same_v<T, DataDecl>) {
                data_set.insert(b.name);
            } else if constexpr (std::is_same_v<T, Sample>) {
                param_set.insert(b.name);
                all_defined.insert(b.name);
            } else if constexpr (std::is_same_v<T, Det>) {
                all_defined.insert(b.name);
            } else if constexpr (std::is_same_v<T, Declare>) {
                all_defined.insert(b.name);
            } else if constexpr (std::is_same_v<T, Observe>) {
                all_defined.insert(b.name);
            } else if constexpr (std::is_same_v<T, Directive>) {
                if (b.kind == "sample" || b.kind == "minimize" ||
                    b.kind == "maximize" || b.kind == "satisfy") {
                    result.inference_mode = b.kind == "sample" ? "sample" :
                                            b.kind == "satisfy" ? "satisfy" : "optimize";
                }
            }
        }, block);
    }

    result.data_names.assign(data_set.begin(), data_set.end());
    result.param_names.assign(param_set.begin(), param_set.end());
    return result;
}

// Original compile (script mode)
std::string compile(const std::vector<Block>& blocks, const std::string& target) {
    check_expanded(blocks);
    if (target == "tfpjs") return compile_tfpjs(blocks);
    if (target == "stan")  return compile_stan(blocks);
    if (target == "z3")    return compile_z3(blocks);
    if (target == "pymc")  return compile_pymc(blocks);
    throw std::runtime_error("Unknown target: " + target + " (available: tfpjs, stan, z3, pymc)");
}

// New compile with options
CompileResult compile(const std::vector<Block>& blocks, const CompileOptions& opts) {
    check_expanded(blocks);
    auto result = extract_metadata(blocks);

    if (opts.mode == "module") {
        if (opts.target == "tfpjs") {
            result.code = compile_tfpjs_module(blocks);
        } else if (opts.target == "pymc") {
            result.code = compile_pymc_module(blocks);
        } else if (opts.target == "stan") {
            // Stan is already structured — use script mode
            result.code = compile_stan(blocks);
        } else if (opts.target == "z3") {
            // Z3 uses script mode for now
            result.code = compile_z3(blocks);
        } else {
            throw std::runtime_error("Unknown target: " + opts.target);
        }
    } else {
        result.code = compile(blocks, opts.target);
    }

    return result;
}

} // namespace statsim
