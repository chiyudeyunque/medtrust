"""Command line interface for MedTrust."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ._version import __version__
from .config import AuditConfig
from .metrics import metric_value
from .pipeline import run_audit


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medtrust",
        description="MedTrust: five-dimensional trustworthiness auditing for clinical prediction models.",
    )
    parser.add_argument("--version", action="version", version=f"MedTrust {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="Audit a model described by a YAML configuration.")
    audit.add_argument("--config", required=True, help="Path to the YAML configuration file.")
    audit.add_argument("--output", default=None, help="Override the report output directory.")
    audit.add_argument("--no-report", action="store_true", help="Compute metrics but do not write files.")
    audit.add_argument("--quiet", action="store_true", help="Suppress per-fold progress output.")

    demo = sub.add_parser("demo", help="Run the bundled heart-failure demonstration.")
    demo.add_argument("--output", default="reports/heart_failure", help="Output directory.")
    demo.add_argument("--quiet", action="store_true", help="Suppress per-fold progress output.")

    sub.add_parser("version", help="Print the MedTrust version.")
    return parser


def _print_summary(results: dict) -> None:
    raw = results["overall"]["raw"]
    cal = results["overall"]["calibrated"]
    auroc = cal["auroc"]
    ci = ""
    if auroc.get("ci_low") is not None and auroc.get("ci_high") is not None:
        ci = f" (95% CI {auroc['ci_low']:.3f}-{auroc['ci_high']:.3f})"
    print("")
    print(f"MedTrust audit complete: {results['model']['display_name']}")
    print(f"  AUROC        {auroc['value']:.3f}{ci}")
    print(f"  ECE          {metric_value(raw['ece']):.3f} -> {metric_value(cal['ece']):.3f} (temperature scaling)")
    print(f"  TrustCard    {results['trustcard']['overall']}")
    if results.get("output_dir"):
        print(f"  Report       {Path(results['output_dir']) / 'report.html'}")
    print("")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "version":
        print(f"MedTrust {__version__}")
        return 0

    try:
        if args.command == "demo":
            config_path = Path(__file__).resolve().parent / "configs" / "heart_failure.yaml"
            config = AuditConfig.from_yaml(config_path)
            output = args.output
            results = run_audit(
                config,
                output_dir=output,
                write_report=True,
                verbose=not args.quiet,
            )
        elif args.command == "audit":
            config = AuditConfig.from_yaml(args.config)
            results = run_audit(
                config,
                output_dir=args.output,
                write_report=not args.no_report,
                verbose=not args.quiet,
            )
        else:
            raise ValueError(f"Unknown command: {args.command}")
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"MedTrust error: {exc}", file=sys.stderr)
        return 1

    _print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
