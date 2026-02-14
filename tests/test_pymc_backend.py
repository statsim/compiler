#!/usr/bin/env python
"""Integration checks for the PyMC backend."""

from __future__ import annotations

import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path


def compile_model(binary: Path, model: Path, target: str = "pymc") -> str:
    proc = subprocess.run(
        [str(binary), str(model), "--target", target],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"compile failed for {model.name} ({target})\n"
            f"stdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}"
        )
    return proc.stdout


def require_contains(text: str, needle: str, label: str) -> None:
    if needle not in text:
        raise AssertionError(f"missing `{needle}` in {label}")


def assert_python_syntax(code: str, label: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", encoding="utf-8", delete=False
    ) as tmp:
        tmp.write(code)
        tmp_path = Path(tmp.name)
    try:
        py_compile.compile(str(tmp_path), doraise=True)
    except py_compile.PyCompileError as exc:
        raise AssertionError(f"python syntax check failed for {label}: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)


def check_sampling_model(binary: Path, model: Path, snippets: list[str]) -> None:
    code = compile_model(binary, model, "pymc")
    require_contains(code, "import pymc as pm", model.name)
    require_contains(code, "with pm.Model() as model:", model.name)
    require_contains(code, "trace = pm.sample(", model.name)
    for snippet in snippets:
        require_contains(code, snippet, model.name)
    assert_python_syntax(code, model.name)


def check_optimization_model(binary: Path, model: Path) -> None:
    code = compile_model(binary, model, "pymc")
    require_contains(code, "RuntimeError", model.name)
    require_contains(code, "not supported by PyMC", model.name)
    assert_python_syntax(code, model.name)


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: test_pymc_backend.py <statsim-lang-binary> <repo-root>", file=sys.stderr)
        return 2

    binary = Path(sys.argv[1]).resolve()
    repo_root = Path(sys.argv[2]).resolve()
    examples_dir = repo_root / "spec" / "examples"

    sampling_checks: dict[str, list[str]] = {
        "01_coin_flip.sm": [
            "pm.Beta(\"p\", alpha=1, beta=1)",
            "pm.Binomial(\"x\", n=10, p=p, observed=7)",
            "draws=5000",
        ],
        "02_ab_test.sm": [
            "pm.Beta(\"p_A\", alpha=1, beta=1)",
            "pm.Deterministic(\"prob_B_better\", (diff > 0))",
            "draws=10000",
        ],
        "03_linear_reg.sm": [
            "pm.HalfNormal(\"sigma\", sigma=5)",
            "pm.Normal(\"y\", mu=(a + (b * x)), sigma=sigma, observed=y, shape=N)",
        ],
        "04_robust_reg.sm": [
            "pm.Exponential(\"nu\", lam=(1 / 30))",
            "pm.StudentT(\"y\", nu=nu, mu=(a + (b * x)), sigma=sigma, observed=y, shape=N)",
        ],
        "05_hierarchical.sm": [
            "pm.HalfCauchy(\"tau\", beta=5)",
            "pm.Normal(\"theta\", mu=mu, sigma=tau, shape=J)",
        ],
        "06_mixture.sm": [
            "pm.Dirichlet(\"w\", a=[1, 1, 1])",
            "pm.Mixture(\"y\", w=w, comp_dists=pm.Normal.dist(mu=mu, sigma=sigma), observed=y, shape=N)",
        ],
        "07_gp.sm": [
            "def sqdist(a, b):",
            "pm.MvNormal(\"y\", mu=0, cov=K, observed=y)",
        ],
        "08_ar2.sm": [
            "for t in range(3, T + 1):",
            "y[((t - 1)) - 1]",
            "y[(t) - 1]",
        ],
        "09_changepoint.sm": [
            "pm.DiscreteUniform(\"tau\", lower=1, upper=T)",
            "pt.switch((t < tau), rate_1, rate_2)",
            "for t in range(1, T + 1):",
        ],
        "11_horseshoe.sm": [
            "pm.HalfCauchy(\"lambda_beta\", beta=1, shape=D)",
            "pm.Normal(\"beta\", mu=0, sigma=(tau * lambda_beta), shape=D)",
        ],
    }

    for model_name, snippets in sampling_checks.items():
        check_sampling_model(binary, examples_dir / model_name, snippets)

    check_optimization_model(binary, examples_dir / "10_portfolio.sm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
