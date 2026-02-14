# statsim-lang: Compiler Plan

## What

C++ transpiler: `.sm` math notation → PyMC / Stan / NumPyro / TFP / TFP.js / Z3 code strings. Does NOT run inference. ~2000 lines C++.

```
p ~ Beta(1, 1)
x ~ Bin(10, p) | 7
sample(10000)
```
→ ~20 lines Stan, ~15 lines PyMC, etc.

```
statsim-lang (C++ core)
  ├── CLI:     statsim-lang model.sm --target pymc     (native binary)
  ├── Python:  pip install statsim-lang                (pybind11)
  ├── Node:    npx statsim-lang                        (napi)
  └── Browser: statsim-lang.wasm                       (emscripten)

All call: parse(source) → Block[], compile(blocks, target) → string
Tests only: Python/Node execute generated code against real PPL frameworks
```

---

## Language Spec

### 9 Line Types (self-classifying by syntax)

| Pattern | Type | Example |
|---------|------|---------|
| `~ Dist` | sample | `p ~ Beta(1, 1)` |
| `~ Dist \|` | observe | `x ~ Bin(10, p) \| 7` |
| `name =` | deterministic | `delta = p_B - p_A` |
| bare boolean | constraint | `a > 0` |
| `name : Type` | declaration | `w[i] : Real[0,1], i=1:3` |
| `name(args) =` | function | `logistic(x) = 1/(1+exp(-x))` |
| `Name(args):` + indent | submodel | `Horseshoe(tau): ...` |
| `factor(expr)` | raw log-prob | `factor(-lambda * abs(theta))` |
| keyword | directive | `sample(5000)` / `minimize(x)` / `satisfy` |

Plus: `data x` for external bindings. Undefined names inferred as data.

### Suffixes

```
, i=1:N              plate
, i=1:N, j=1:M       crossed plates
, i=1:N, j=1:N, i<j  filtered range
T[lo, hi]            truncation
C[lo, hi]            censoring
```

### Expressions

Operators: `+ - * / ^ % @ (matmul) ' (transpose) > < >= <= == != && || !`
Indexing: `x[i]  x[i,j]  x[i,]  x[,j]`
Built-ins: `exp log sqrt abs sin cos expit logit softmax sum prod mean var sd diag inv det tr chol sqdist dot outer pdf logpdf cdf if(c,a,b) ode(fn,init,t)`
Constants: `I pi e`

### Distributions

**Continuous:** N, LogN, HalfN, StudentT, Cauchy, HalfCauchy, Exp, Gamma, InvGamma, Beta, Uniform, Laplace, Weibull, VonMises
**Multivariate:** MvN, LKJ, Wishart, InvWishart, Dirichlet
**Discrete:** Bernoulli, Bin, Poisson, NegBin, Categorical, DiscreteUniform, Multinomial
**Special:** ZIP, ZINB, Mix(weights, Dist)

### Submodels (macro expansion)

```
Horseshoe(tau):
  lambda ~ HalfCauchy(1)
  ~ N(0, tau * lambda)          # unnamed ~ = output

beta[d] ~ Horseshoe(tau), d=1:D
# expands to:
# lambda_beta[d] ~ HalfCauchy(1), d=1:D
# beta[d] ~ N(0, tau * lambda_beta[d]), d=1:D
```

Compilation = inline with name-prefixing. No runtime.

---

## Targets

| Target | Classify vars? | Dep sort? | Expr rewrite? |
|--------|---------------|-----------|---------------|
| PyMC | no | no | no |
| Stan | YES | YES | no |
| NumPyro | no | no | no |
| TFP | no | no | minor |
| TFP.js | no | no | YES (JS) |
| Z3 | no | no | YES (prefix) |

Stan hardest: must sort variables into data/parameters/transformed/generated blocks, toposort deterministics, infer bounds from distributions.

---

## Repo Structure

```
statsim-lang/
├── CMakeLists.txt
├── spec/
│   ├── syntax.ebnf
│   ├── distributions.md          # parameter mapping per backend (THE source of truth)
│   └── examples/*.sm             # 10 reference models
├── src/
│   ├── types.h                   # Block, Expr, Range (~150 lines)
│   ├── parser.cpp                # source → Block[] (~400 lines)
│   ├── expr_parser.cpp           # string → Expr tree (~300 lines)
│   ├── classify.cpp              # variable roles for Stan (~50 lines)
│   ├── dep_sort.cpp              # toposort (~30 lines)
│   ├── expand.cpp                # submodel expansion (~100 lines)
│   ├── backends/{pymc,stan,numpyro,tfp,tfpjs,z3}.cpp  (~100 lines each)
│   └── main.cpp
├── bindings/
│   ├── python.cpp                # pybind11 (~50 lines)
│   ├── node.cpp                  # napi (~50 lines)
│   └── wasm.cpp                  # emscripten (~50 lines)
└── tests/
    ├── unit/*.cpp                # C++ tests: parse, expr, backends (Catch2)
    ├── integration/              # Python/Node scripts that RUN generated code
    │   ├── run_{pymc,stan,numpyro,tfp,z3}.py
    │   └── run_tfpjs.js
    ├── fixtures/                 # expected output: 10 models × 6 backends
    └── validate.py               # orchestrator: compile → execute → report
```

---

## Core Types (types.h)

```cpp
struct Expr;
using ExprPtr = std::shared_ptr<Expr>;

using Expr = std::variant<
    Lit, StrLit, Ref, BinOp, UnaryOp, Call,
    Index, Array, IfExpr, Transpose>;

struct Range { std::string var; ExprPtr lo, hi, filter; };

using Block = std::variant<
    Sample, Observe, Det, Constrain, Declare, Factor,
    DataDecl, FuncDef, SubmodelDef, Directive>;

// Public API (same across all bindings)
std::vector<Block> parse(const std::string& source);
std::string compile(const std::vector<Block>& blocks, const std::string& target);
```

---

## Phases

### Phase 0: Golden Examples (Week 1)

Write 10 `.sm` files + expected output for 6 backends = 60 fixtures. No code.

```
01_coin_flip       05_hierarchical     09_changepoint
02_ab_test         06_mixture          10_portfolio
03_linear_reg      07_gp
04_robust_reg      08_ar2
```

Also: `spec/syntax.ebnf`, `spec/distributions.md` (param mapping table). Forces every ambiguity to surface before coding.

### Phase 1: Parser + PyMC (Weeks 2-3)

Hand-rolled recursive descent parser. Expression parser with precedence climbing. PyMC backend (easiest: sequential emit, no reorg).

Validation loop:
```bash
./statsim-lang examples/01_coin_flip.sm --target pymc > /tmp/m.py
python /tmp/m.py   # must exit 0
```

### Phase 2: Stan (Week 4)

Add classify + dep_sort + bounds inference. Hardest backend — once this works, rest is easier.

### Phase 3: NumPyro + TFP + TFP.js (Weeks 5-6)

NumPyro ≈ PyMC with different names. TFP emits log-prob function. TFP.js mirrors TFP in JS.

### Phase 4: Z3 + Submodels + Bindings (Weeks 7-8)

Z3 for constraint/optimization. Submodel expansion (~100 lines). pybind11 + emscripten + napi wrappers.

### Phase 5: Hardening (Week 9)

Nested indexing, time-series `t-1`, matrix ops, truncation/censoring, plates (vectorized vs unrolled per backend). Exit: 10 models × 6 backends = 60 compile-and-run tests pass.

---

## Validation

```
Level 1 — Parse:      source → blocks           (C++ unit test, <1ms)
Level 2 — Emit:       blocks → code string       (C++ unit test, <1ms)
Level 3 — Execute:    generated code runs         (integration, seconds)
Level 4 — Correct:    posterior matches analytical (integration, minutes)
Level 5 — Consistent: backends agree within 5%    (cross-backend)
```

Orchestrator (`tests/validate.py`) calls CLI binary, writes temp files, executes with python/node/cmdstan, reports pass/fail matrix.

### Distribution Mapping (biggest bug source)

One definitive table in `spec/distributions.md`. Every cell = a test case.

```
statsim       PyMC                         Stan               NumPyro            TFP.js
N(mu,s)       Normal('x',mu=mu,sigma=s)    normal(mu,s)       Normal(mu,s)       Normal(mu,s)
Exp(r)        Exponential('x',lam=r)       exponential(r)     Exponential(r)     Exponential(r)
HalfCauchy(s) HalfCauchy('x',beta=s)       cauchy(0,s) T[0,]  HalfCauchy(s)      HalfCauchy(s)
Gamma(a,b)    Gamma('x',alpha=a,beta=b)    gamma(a,b)         Gamma(a,rate=b)    Gamma(a,rate=b)
```

---

## Milestones

```
✓ 10 .sm files + syntax.ebnf + distributions.md
✓ Parser handles all 9 line types + expressions
✓ Stan:    10/10 compile and pass stanc v2.38
✓ TFP.js:  10/10 compile and pass Node.js runtime
✓ Z3:      constraint/optimization models work
✓ PyMC:    11/11 models compile (syntax validation tests)
□ NumPyro: 10/10 compile and execute
✓ Submodel expansion across all backends
✓ Module mode (compile → runner) for TFP.js + PyMC
✓ FuncDef emission in all backends
✓ Host function injection (Call In): PyMC + TFP.js
✓ Model composition (Compose Out): PymcRunner.build() + TfpjsRunner.build()
✓ pybind11 + wasm bindings
□ napi bindings
□ Cross-backend posterior consistency <5%
□ pip install statsim-lang + npm install @statsim/lang
```
