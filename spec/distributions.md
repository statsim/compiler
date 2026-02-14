# Distribution Parameter Mapping

THE source of truth for distribution names and parameter translation across backends.
Every cell is a test case.

Legend:
- `—` = not applicable for this backend
- `(missing)` = not yet implemented in that backend's library; needs to be added or worked around

## Continuous

| statsim | TFP.js | Stan | PyMC | NumPyro |
|---------|--------|------|------|---------|
| `N(mu, sigma)` | `Normal({ loc: mu, scale: sigma })` | `normal(mu, sigma)` | `Normal('x', mu=mu, sigma=sigma)` | `Normal(mu, sigma)` |
| `LogN(mu, sigma)` | `LogNormal({ loc: mu, scale: sigma })` | `lognormal(mu, sigma)` | `Lognormal('x', mu=mu, sigma=sigma)` | `LogNormal(mu, sigma)` |
| `HalfN(sigma)` | `(missing)` | `normal(0, sigma) T[0,]` | `HalfNormal('x', sigma=sigma)` | `HalfNormal(sigma)` |
| `StudentT(nu, mu, sigma)` | `StudentT({ df: nu, loc: mu, scale: sigma })` | `student_t(nu, mu, sigma)` | `StudentT('x', nu=nu, mu=mu, sigma=sigma)` | `StudentT(nu, mu, sigma)` |
| `Cauchy(mu, sigma)` | `(missing)` | `cauchy(mu, sigma)` | `Cauchy('x', alpha=mu, beta=sigma)` | `Cauchy(mu, sigma)` |
| `HalfCauchy(sigma)` | `(missing)` | `cauchy(0, sigma) T[0,]` | `HalfCauchy('x', beta=sigma)` | `HalfCauchy(sigma)` |
| `Exp(rate)` | `Exponential({ rate: rate })` | `exponential(rate)` | `Exponential('x', lam=rate)` | `Exponential(rate)` |
| `Gamma(a, b)` | `Gamma({ concentration: a, rate: b })` | `gamma(a, b)` | `Gamma('x', alpha=a, beta=b)` | `Gamma(a, rate=b)` |
| `InvGamma(a, b)` | `(missing)` | `inv_gamma(a, b)` | `InverseGamma('x', alpha=a, beta=b)` | `InverseGamma(a, b)` |
| `Beta(a, b)` | `Beta({ concentration1: a, concentration0: b })` | `beta(a, b)` | `Beta('x', alpha=a, beta=b)` | `Beta(a, b)` |
| `Uniform(lo, hi)` | `Uniform({ low: lo, high: hi })` | `uniform(lo, hi)` | `Uniform('x', lower=lo, upper=hi)` | `Uniform(lo, hi)` |
| `Laplace(mu, b)` | `(missing)` | `double_exponential(mu, b)` | `Laplace('x', mu=mu, b=b)` | `Laplace(mu, b)` |
| `Weibull(a, b)` | `(missing)` | `weibull(a, b)` | `Weibull('x', alpha=a, beta=b)` | `Weibull(a, b)` |
| `VonMises(mu, kappa)` | `(missing)` | `von_mises(mu, kappa)` | `VonMises('x', mu=mu, kappa=kappa)` | `VonMises(mu, kappa)` |

## Multivariate

| statsim | TFP.js | Stan | PyMC | NumPyro |
|---------|--------|------|------|---------|
| `MvN(mu, cov)` | `MultivariateNormalDiag({ loc: mu, scaleDiag: diag })` | `multi_normal(mu, cov)` | `MvNormal('x', mu=mu, cov=cov)` | `MultivariateNormal(mu, cov)` |
| `LKJ(n, eta)` | `(missing)` | `lkj_corr(eta)` | `LKJCorr('x', n=n, eta=eta)` | `LKJCholesky(n, eta)` |
| `Wishart(nu, S)` | `(missing)` | `wishart(nu, S)` | `Wishart('x', nu=nu, V=S)` | `Wishart(nu, S)` |
| `InvWishart(nu, S)` | `(missing)` | `inv_wishart(nu, S)` | `InverseWishart('x', nu=nu, psi=S)` | `InverseWishart(nu, S)` |
| `Dirichlet(alpha)` | `Dirichlet({ concentration: alpha })` | `dirichlet(alpha)` | `Dirichlet('x', a=alpha)` | `Dirichlet(alpha)` |

## Discrete

| statsim | TFP.js | Stan | PyMC | NumPyro |
|---------|--------|------|------|---------|
| `Bernoulli(p)` | `Bernoulli({ probs: p })` | `bernoulli(p)` | `Bernoulli('x', p=p)` | `Bernoulli(probs=p)` |
| `Bin(n, p)` | `(missing)` | `binomial(n, p)` | `Binomial('x', n=n, p=p)` | `Binomial(n, probs=p)` |
| `Poisson(rate)` | `Poisson({ rate: rate })` | `poisson(rate)` | `Poisson('x', mu=rate)` | `Poisson(rate)` |
| `NegBin(r, p)` | `(missing)` | `neg_binomial(r, p)` | `NegativeBinomial('x', n=r, p=p)` | `NegativeBinomial2(r, p)` |
| `Categorical(probs)` | `Categorical({ probs: probs })` | `categorical(probs)` | `Categorical('x', p=probs)` | `Categorical(probs=probs)` |
| `DiscreteUniform(lo, hi)` | `(missing)` | — (manual) | `DiscreteUniform('x', lower=lo, upper=hi)` | `DiscreteUniform(lo, hi)` |
| `Multinomial(n, probs)` | `(missing)` | `multinomial(n, probs)` | `Multinomial('x', n=n, p=probs)` | `Multinomial(n, probs=probs)` |

## Special

| statsim | TFP.js | Stan | PyMC | NumPyro |
|---------|--------|------|------|---------|
| `ZIP(rate, pi)` | `(missing)` | — (manual mixture) | `ZeroInflatedPoisson('x', psi=pi, mu=rate)` | `ZeroInflatedPoisson(gate=pi, rate=rate)` |
| `ZINB(r, p, pi)` | `(missing)` | — (manual mixture) | `ZeroInflatedNegativeBinomial('x', psi=pi, n=r, p=p)` | `ZeroInflatedNegativeBinomial(gate=pi, concentration=r, rate=p)` |
| `Mix(w, [D1, D2, ...])` | `MixtureSameFamily({ mixtureDist: Cat(w), componentDist: ... })` | (manual `log_mix`) | `Mixture('x', w=w, comp_dists=[...])` | `MixtureSameFamily(Cat(w), ...)` |

## Z3 Backend

Z3 is a constraint solver, not a PPL. Distributions are handled differently:

- **Continuous priors** → declared as `Real` variables with bound constraints
- **Discrete priors** → declared as `Int` variables with bound constraints
- **Observations** → soft constraints via `assert` (or optimization objectives)
- **Distribution semantics** → only bounds and modes are extractable; no sampling

| statsim | Z3 |
|---------|-----|
| `N(mu, sigma)` | `Real('x')` |
| `Beta(a, b)` | `Real('x'); assert(x >= 0, x <= 1)` |
| `Uniform(lo, hi)` | `Real('x'); assert(x >= lo, x <= hi)` |
| `Bernoulli(p)` | `Int('x'); assert(Or(x == 0, x == 1))` |
| `Bin(n, p)` | `Int('x'); assert(x >= 0, x <= n)` |
| `Poisson(rate)` | `Int('x'); assert(x >= 0)` |

## Notes

1. **TFP.js constructor pattern**: Always `new tfd.Name({ param: value })` with named parameters in an object.
2. **PyMC name parameter**: All PyMC distributions take a string name as the first positional argument.
3. **Stan truncation**: `T[lo, hi]` suffix. HalfNormal and HalfCauchy are emitted as truncated distributions.
4. **Stan indexing**: 1-based. All other backends are 0-based.
5. **NumPyro**: Generally follows the same parameterization as TFP Python.
6. **Missing TFP.js distributions**: Can be added to the TFP.js library directly (user's own project at `/home/anton/projects/tfp.js`).
