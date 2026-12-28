"""Generate offline tables from existing FLEX results, or only the model predictions."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import yaml

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))
    __package__ = "tools.audit"
if str(HERE.parents[1] / "src") not in sys.path:
    sys.path.insert(0, str(HERE.parents[1] / "src"))

from .audit import Audit
from .config import load_config
from .discovery import discover
from .reporting import Reports
from .theory import grid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "analysis.yaml")
    parser.add_argument("--input", action="append", type=Path, help="Override YAML input roots. Repeat for more.")
    parser.add_argument("--output", type=Path, help="A new or empty directory outside the repository")
    parser.add_argument("--theory-only", action="store_true", help="Only compute the independent planning tables")
    parser.add_argument("--format", choices=["csv", "tsv"], default="csv")
    parser.add_argument("--figures", action="store_true", help="Also produce offline paper figures")
    args = parser.parse_args(argv)
    if args.input and args.theory_only:
        parser.error("--input cannot be used with --theory-only")
    try:
        config = load_config(args.config)
        base = args.config.resolve().parent
        if args.input:
            config["inputs"] = [str(p.resolve()) for p in args.input]
        theory, crossovers = grid(config["theory"])
        if not args.theory_only:
            jobs, issues = discover(config["inputs"], base)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = args.output or base / config["output"] / stamp
        with Reports(output, "\t" if args.format == "tsv" else ",", theory_only=args.theory_only) as reports:
            reports.tables["theory"] = theory
            reports.tables["crossovers"] = crossovers
            audit = Audit(config, reports)
            if not args.theory_only:
                for path, code, detail in issues:
                    reports.issue(code, path, detail)
                for folder, experiment in jobs.items():
                    audit.ingest(folder, experiment)
                audit.finish()
        print(f"Reports: {reports.output}")
        print(f"Modeled rows: {len(theory)}, accepted runs: {audit.eligible}, errors: {reports.errors}")
        if args.figures:
            from .figures import render
            render(reports.output, theory, reports.tables["budgets"], reports.tables["targets"])
    except (OSError, ValueError, TypeError, ImportError, yaml.YAMLError) as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        return 2
    if reports.errors:
        print("Check the integrity table before using partial results.", file=sys.stderr)
    return int(reports.errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
