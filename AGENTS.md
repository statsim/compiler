# Project briefing — StatSim Lang

## What this is

StatSim Language — a C++ transpiler (~2600 lines) that compiles `.sm` math notation into multiple PPL backend code strings. See `PLAN.md` for the original design document.

## Architecture
- C++ for compiler (C++17, CMake, Catch2 for tests)
- Hand-rolled recursive descent parser + precedence-climbing expression parser
- Each backend is a self-contained .cpp file in `src/backends/`
- `parse(source) → Block[]`, `expand(blocks) → Block[]`, `compile(blocks, target) → string`
- TFP.js (one of the targets) is a lib i develop. so any problems can be fixed on the lib level

## Backend priority
TFP.js → Stan → Z3 → PyMC → NumPyro

## Current status
- **TFP.js**: 10/10 models pass Node.js runtime validation (773 lines)
- **Stan**: 10/10 models pass stanc v2.38 (829 lines)
- **Z3**: model 10 (portfolio optimization) validated with Z3 Python API (~320 lines)
- **PyMC, NumPyro**: not yet implemented

## Definition of done

- Language is flexible and powerful enough to implement the core features of StatSim.
- It works for multiple compilation targets (e.g., PyMC, Stan, NumPyro, TFP, WebPPL, Z3, Plain JS).

## Constraints
- Backends are independent — each has its own `emit_expr()` and `emit_dist()`. No shared base class. This is intentional for maintainability.
- Only Stan backend needs `classify()` and `topo_sort()`. Other backends emit sequentially.

## Facts
If you discover something important about the development process, which can be useful by other agents, add it here:
- Check `.env` for tool paths: `CMDSTAN=/home/anton/tools/cmdstan`, `TFPJS=/home/anton/projects/tfp.js`
- Stan: stanc v2.38 requires new array syntax: `array[N] real x` not `real x[N]`
- Stan: integer division `1/30` truncates to 0 — emit `1.0 / 30` instead
- Stan: Dirichlet needs vector arg, not array — emit `[1.0, 1.0, 1.0]'` not `{1, 1, 1}`
- Stan: data vars used as vector dimensions must be `int`, not `real`
- Stan: transformed params need type inference (matrix expressions → `matrix[N,N]`)
- TFP.js: `Binomial`, `NegBin`, `MultivariateNormalTriL` not in TFP.js — polyfilled in generated code
- TFP.js: use `tfp.math.cholesky()` not `tf.linalg.cholesky()` (latter doesn't exist)
- TFP.js: `.gather()` requires int32 indices — use plain JS arithmetic `(t - 1)` not `tf.sub(t, 1)`
- TFP.js: `SoftmaxCentered` bijector not available — fall back to `Identity`
- Backends are ~600-800 lines each in practice, not ~100 as PLAN.md estimated
- Plate-aware emission: simple plates vectorize (`x[i]` strips to `x`), offset indexing (`y[t-1]`) requires loop emission
- Z3: only handles optimization models (minimize/maximize/satisfy); sampling models emit RuntimeError
- Z3: nonlinear optimization (`w' @ cov @ w`) is very slow for 3+ variables — known Z3 limitation with nlsat
- Submodels: macro expansion in `expand.cpp`, happens before compilation. Internal vars get `_caller` suffix and plate indices.
- Tests run offline via `ctest` + `tests/test_pymc_backend.py`; avoid unconditional `FetchContent` dependencies in CMake.
- `FuncDef` (`f(x) = expr`) emits as inline functions in all backends (PyMC: `def f(x):`, TFP.js: `function f(x){}`, Stan: `functions { real f(real x){} }`, Z3: `def f(x):`).
- Host function injection (Call In): unknown calls in `.sm` pass through verbatim. No `extern` keyword needed — backends auto-detect.
  - PyMC: `exec()` namespace injection — `runner.run(data, hazard=my_fn)` just works.
  - TFP.js: auto-detects unknown calls at compile time, generates `const { encode } = ext` destructuring. Runner auto-separates callables from data: `runner.run({ images, labels, encode: myFn })`.
- Model composition (Compose Out): `PymcRunner.build()` returns `pm.Model`, `TfpjsRunner.build()` returns `{ targetLogProb, bijectors, ... }`. Both support host-side extension.
- Module mode: `compile(blocks, {target, "module"})` returns `CompileResult` with code + metadata. Used by runners (`PymcRunner`, `TfpjsRunner`).
