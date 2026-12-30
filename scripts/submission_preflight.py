"""Fast, dependency-free checks to run before submitting ScopeGuard."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import py_compile
import sys

ROOT = Path(__file__).resolve().parents[1]

# The held-out set is frozen. Changing it would invalidate the evaluation protocol.
HOLDOUT_SHA256 = "3e3a971cce115818f9335cd7b70266393862d5ae54717789ad035d62cece90fe"

REQUIRED = (
    "README.md",
    "requirements.txt",
    "requirements-dev.txt",
    "pyproject.toml",
    "data/sample_blueprint.md",
    "data/test_cases.json",
    "data/holdout_cases.json",
    "data/demo_scenarios.json",
    "app/streamlit_app.py",
    "evaluation/evaluate.py",
)

FORBIDDEN_NAMES = {".env", ".env.local", ".env.production"}


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    raise SystemExit(1)


def main() -> int:
    missing = [path for path in REQUIRED if not (ROOT / path).is_file()]
    if missing:
        fail(f"missing required files: {', '.join(missing)}")

    holdout = ROOT / "data" / "holdout_cases.json"
    digest = hashlib.sha256(holdout.read_bytes()).hexdigest()
    if digest != HOLDOUT_SHA256:
        fail("data/holdout_cases.json has changed; restore the frozen held-out set")

    forbidden = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if ".git" in path.parts or ".venv" in path.parts or ".cache" in path.parts:
            continue
        if path.name in FORBIDDEN_NAMES:
            forbidden.append(path.relative_to(ROOT))
    if forbidden:
        fail(f"secret file(s) present: {', '.join(map(str, forbidden))}")

    # Compile Python files without importing optional runtime dependencies.
    errors = []
    for directory in (ROOT / "src", ROOT / "app", ROOT / "evaluation", ROOT / "tests", ROOT / "scripts"):
        if not directory.exists():
            continue
        for path in directory.rglob("*.py"):
            try:
                py_compile.compile(str(path), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(str(exc))
    if errors:
        fail("Python compilation failed:\n" + "\n".join(errors))

    print("PASS: required files present")
    print("PASS: held-out set is unchanged")
    print("PASS: no local secret files found")
    print("PASS: Python files compile")
    print("Next: run `python -m pytest`, then `python evaluation/evaluate.py` in a fully provisioned environment.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
