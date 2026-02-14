cmake_minimum_required(VERSION 3.16)
project(statsim-lang VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- Core library (shared between CLI and tests) ---
add_library(statsim_core STATIC
  src/parser.cpp
  src/expr_parser.cpp
  src/compile.cpp
  src/classify.cpp
  src/dep_sort.cpp
  src/expand.cpp
  src/backends/tfpjs.cpp
  src/backends/stan.cpp
  src/backends/z3.cpp
  src/backends/pymc.cpp
)
target_include_directories(statsim_core PUBLIC src)
set_target_properties(statsim_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- CLI binary ---
add_executable(statsim-lang src/main.cpp)
target_link_libraries(statsim-lang PRIVATE statsim_core)

# --- WASM binding (emscripten) ---
if(EMSCRIPTEN)
  add_executable(statsim_wasm bindings/wasm.cpp)
  target_link_libraries(statsim_wasm PRIVATE statsim_core)
  set_target_properties(statsim_wasm PROPERTIES OUTPUT_NAME "statsim")
  target_link_options(statsim_wasm PRIVATE
    --bind
    -sALLOW_MEMORY_GROWTH=1
    -sMODULARIZE=1
    -sEXPORT_NAME=createStatsim
    -sNO_DISABLE_EXCEPTION_CATCHING
  )
endif()

# --- Python binding (pybind11) ---
option(BUILD_PYTHON "Build Python bindings" OFF)
if(BUILD_PYTHON)
  find_package(pybind11 REQUIRED)
  pybind11_add_module(_core bindings/python.cpp)
  target_link_libraries(_core PRIVATE statsim_core)
  install(TARGETS _core DESTINATION statsim_compiler)
endif()

# --- Tests ---
include(CTest)
if(BUILD_TESTING)
  find_package(Python COMPONENTS Interpreter REQUIRED)
  add_test(
    NAME pymc_backend
    COMMAND ${Python_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_pymc_backend.py
            $<TARGET_FILE:statsim-lang> ${CMAKE_SOURCE_DIR}
  )
endif()
