#include "../src/types.h"
#include <emscripten/bind.h>
#include <map>
#include <string>
#include <sstream>

using namespace emscripten;

// Opaque handle store — avoids serializing AST across WASM boundary
static std::map<int, std::vector<statsim::Block>> store;
static int next_handle = 1;

static int wasm_parse(const std::string& source) {
    store[next_handle] = statsim::parse(source);
    return next_handle++;
}

static int wasm_expand(int handle) {
    auto it = store.find(handle);
    if (it == store.end()) return -1;
    store[next_handle] = statsim::expand(it->second);
    return next_handle++;
}

static std::string wasm_compile_script(int handle, const std::string& target) {
    auto it = store.find(handle);
    if (it == store.end()) return "{\"error\":\"invalid handle\"}";
    try {
        return statsim::compile(it->second, target);
    } catch (const std::exception& e) {
        return std::string("{\"error\":\"") + e.what() + "\"}";
    }
}

static val wasm_compile_module(int handle, const std::string& target) {
    auto it = store.find(handle);
    if (it == store.end()) {
        val result = val::object();
        result.set("error", std::string("invalid handle"));
        return result;
    }
    try {
        auto r = statsim::compile(it->second, {target, "module"});
        val result = val::object();
        result.set("code", r.code);
        val data_names = val::array();
        for (size_t i = 0; i < r.data_names.size(); i++)
            data_names.set(i, r.data_names[i]);
        result.set("dataNames", data_names);
        val param_names = val::array();
        for (size_t i = 0; i < r.param_names.size(); i++)
            param_names.set(i, r.param_names[i]);
        result.set("paramNames", param_names);
        result.set("inferenceMode", r.inference_mode);
        return result;
    } catch (const std::exception& e) {
        val result = val::object();
        result.set("error", std::string(e.what()));
        return result;
    }
}

static void wasm_free(int handle) {
    store.erase(handle);
}

static void wasm_free_all() {
    store.clear();
    next_handle = 1;
}

EMSCRIPTEN_BINDINGS(statsim) {
    function("parse", &wasm_parse);
    function("expand", &wasm_expand);
    function("compileScript", &wasm_compile_script);
    function("compileModule", &wasm_compile_module);
    function("free", &wasm_free);
    function("freeAll", &wasm_free_all);
}
