#include "../src/types.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>

namespace py = pybind11;

// Opaque wrapper around Block vector
struct BlockList {
    std::vector<statsim::Block> blocks;
    size_t size() const { return blocks.size(); }
};

PYBIND11_MODULE(_core, m) {
    m.doc() = "statsim-lang compiler core";

    py::class_<BlockList>(m, "BlockList")
        .def("__len__", &BlockList::size)
        .def("__repr__", [](const BlockList& b) {
            return "<BlockList with " + std::to_string(b.size()) + " blocks>";
        });

    m.def("parse", [](const std::string& source) {
        BlockList bl;
        bl.blocks = statsim::parse(source);
        return bl;
    }, py::arg("source"), "Parse .sm source into a block list");

    m.def("expand", [](const BlockList& bl) {
        BlockList result;
        result.blocks = statsim::expand(bl.blocks);
        return result;
    }, py::arg("blocks"), "Expand submodel invocations");

    m.def("compile_script", [](const BlockList& bl, const std::string& target) {
        return statsim::compile(bl.blocks, target);
    }, py::arg("blocks"), py::arg("target"),
    "Compile blocks to target code (script mode)");

    m.def("compile_module", [](const BlockList& bl, const std::string& target) {
        auto r = statsim::compile(bl.blocks, {target, "module"});
        py::dict result;
        result["code"] = r.code;
        result["data_names"] = r.data_names;
        result["param_names"] = r.param_names;
        result["inference_mode"] = r.inference_mode;
        return result;
    }, py::arg("blocks"), py::arg("target"),
    "Compile blocks to target code (module mode) with metadata");
}
