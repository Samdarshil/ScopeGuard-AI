#!/usr/bin/env python3
"""Reproduce the evaluation.

    python evaluation/evaluate.py          # local and deterministic
    python evaluation/evaluate.py --llm    # also scores the configured language model
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scopeguard.config import Settings  # noqa: E402
from scopeguard.evaluation.report import methods_table, render_markdown  # noqa: E402
from scopeguard.evaluation.runner import run_evaluation  # noqa: E402
from scopeguard.llm import LLMError, LLMReasoner, build_provider  # noqa: E402


def git_commit() -> str:
    """Commit the results were produced from, marked if source or data had local edits."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "src", "data", "evaluation/evaluate.py"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{head} (with uncommitted changes)" if dirty else head


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", action="store_true", help="also evaluate the configured language model")
    parser.add_argument("--out", type=Path, default=ROOT / "evaluation" / "results")
    args = parser.parse_args()

    settings = Settings.from_env()
    reasoner = None
    if args.llm:
        try:
            provider = build_provider(settings)
        except LLMError as exc:
            parser.error(str(exc))
        if provider is None:
            parser.error("--llm needs LLM_PROVIDER, LLM_MODEL and a key. See .env.example.")
        reasoner = LLMReasoner(provider)

    report = run_evaluation(settings, reasoner=reasoner, progress=lambda m: print(f"... {m}", file=sys.stderr))

    run_info = {
        "Date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "Code version": git_commit(),
        "Python": platform.python_version(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    stem = "llm_" if args.llm else ""
    (args.out / f"{stem}report.md").write_text(render_markdown(report, run_info), encoding="utf-8")
    (args.out / f"{stem}metrics.json").write_text(
        json.dumps({"run": run_info, **report}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for split in ("development", "holdout"):
        if report[split]:
            cases = report[split]["cases"]
            with open(args.out / f"{stem}predictions_{split}.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(cases[0]))
                writer.writeheader()
                writer.writerows(cases)

    for split in ("holdout", "development"):
        if report[split]:
            print(f"\n{split.upper()} (n={report[split]['n']})")
            print(methods_table(report[split]["methods"]))
    print(f"\nFull report: {args.out / (stem + 'report.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
