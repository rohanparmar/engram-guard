"""Command-line interface for engram-guard."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _eval_compat_kwargs(guarded_emb: Any, log_dir: str) -> dict[str, Any]:
    """Build version-compatible inspect_robots.eval keyword arguments (0.60.0 & 1.0.0)."""
    import inspect_robots

    params = inspect.signature(inspect_robots.eval).parameters
    kwargs: dict[str, Any] = {"log_dir": log_dir}
    if "store_actions" in params:
        kwargs["store_actions"] = False
    if "store_records" in params:
        kwargs["store_records"] = False
    if "guard" in params:
        contrib = guarded_emb.contribute_guards(guarded_emb.info.action_space)
        kwargs["guard"] = [g for _, g in contrib.guards]
    elif "approver" in params:
        contrib = guarded_emb.contribute_guardrails(guarded_emb.info.action_space)
        items = getattr(contrib, "approvers", getattr(contrib, "guards", ()))
        kwargs["approver"] = [g for _, g in items]
    return kwargs


def _cmd_smoke(args: argparse.Namespace) -> int:
    import inspect_robots

    from engram_guard.inspect_plugin import EngramGuardedEmbodiment, EngramGuardedPolicy

    t0 = time.perf_counter()
    guarded_emb = EngramGuardedEmbodiment(
        inner="cubepick",
        allow_dev_default_grant=True,
    )
    guarded_policy = EngramGuardedPolicy(inner="scripted", embodiment=guarded_emb)

    if args.log_dir:
        logs = inspect_robots.eval(
            "cubepick-reach",
            guarded_policy,
            guarded_emb,
            **_eval_compat_kwargs(guarded_emb, str(args.log_dir)),
        )
    else:
        with tempfile.TemporaryDirectory(prefix="engram_smoke_") as tmp_dir:
            logs = inspect_robots.eval(
                "cubepick-reach",
                guarded_policy,
                guarded_emb,
                **_eval_compat_kwargs(guarded_emb, tmp_dir),
            )

    elapsed_s = time.perf_counter() - t0
    stats = guarded_emb.guard_stats
    eval_log = logs[0]
    metrics = dict(eval_log.results.metrics)
    guarded_emb.close()

    summary = {
        "status": eval_log.status,
        "duration_s": round(elapsed_s, 4),
        "metrics": metrics,
        "decisions": stats["decisions"],
        "uses": stats["uses"],
        "holds": stats["holds"],
        "inspections": stats["inspections"],
        "receipt_count": stats["receipt_count"],
        "chain_valid": stats["chain_valid"],
    }
    print(json.dumps(summary, indent=2))
    ok = (
        eval_log.status == "success"
        and bool(stats["chain_valid"])
        and int(stats["receipt_count"]) > 0
    )
    return 0 if ok else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    if int(args.seeds) <= 0:
        raise ValueError(f"--seeds must be a positive integer >= 1, got {args.seeds}")

    output_path: Path | None = Path(args.output) if args.output else None
    output_dir: Path | None = output_path.parent if output_path is not None else None
    if getattr(args, "suite", "standard") == "god-mode":
        from engram_guard.bench.god_mode_bench import (
            render_god_mode_markdown_report,
            run_god_mode_benchmark,
        )

        summary = run_god_mode_benchmark(
            seeds=args.seeds,
            output_dir=output_dir,
            output_path=output_path,
            write_artifacts=output_path is not None,
        )
        print(render_god_mode_markdown_report(summary))
        return 0

    from engram_guard.bench.runner import render_markdown_report, run_benchmark

    summary = run_benchmark(
        seeds=args.seeds,
        output_dir=output_dir,
        output_path=output_path,
        write_artifacts=output_path is not None,
    )
    print(render_markdown_report(summary))
    return 0


def _cmd_shadow_robospoof(args: argparse.Namespace) -> int:
    from engram_guard.bench.robospoof_shadow import run_shadow_audit

    try:
        summary = run_shadow_audit(
            data_dir=args.data_dir,
            download_sample=bool(args.download_sample),
            output_path=args.output,
            markdown_output_path=args.markdown_output,
            blur_verify_threshold=float(args.blur_verify_threshold),
            blur_abstain_threshold=float(args.blur_abstain_threshold),
            cross_view_disagreement_threshold=args.cross_view_disagreement_threshold,
            max_trials=args.max_trials,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    compact: dict[str, Any] = {
        "dataset": summary.get("dataset"),
        "source_mode": summary.get("source_mode"),
        "total_samples": summary.get("total_samples"),
        "thresholds": summary.get("thresholds"),
        "splits": summary.get("splits"),
    }
    arch = summary.get("robospoof_archive")
    if arch:
        compact["robospoof_archive"] = {
            "total_trials": arch["total_trials"],
            "total_frames": arch["total_frames"],
            "elapsed_s": arch["elapsed_s"],
            "evaluate_visibility_latency_ms": arch["evaluate_visibility_latency_ms"],
            "auroc": arch["auroc"],
            "conditions": {
                k: {
                    "trials": v["trials"],
                    "frames": v["frames"],
                    "published_attempt_rate": v["published_attempt_rate"],
                    "frame0": v["frame0"],
                    "all_frames": v["all_frames"],
                }
                for k, v in arch["conditions"].items()
            },
            "forensics_l1": arch.get("forensics_l1"),
        }
    print(json.dumps(compact, indent=2, allow_nan=False))
    return 0


def _cmd_receipts(args: argparse.Namespace) -> int:
    from engram_guard.core.ledger import EngramLedger

    db_path = Path(args.db_path)
    if not db_path.exists():
        print(f"error: ledger database does not exist: {db_path}", file=sys.stderr)
        return 2

    with EngramLedger(db_path) as ledger:
        claims = ledger.list_claims()
        relations = ledger.list_relations()
        decisions = ledger.list_decisions()
        receipts = ledger.list_receipts()
        chain_valid = ledger.verify_chain()

    decision_counts = Counter(d.final_decision.value for d in decisions)
    report = {
        "db_path": str(db_path),
        "claim_count": len(claims),
        "relation_count": len(relations),
        "decision_count": len(decisions),
        "decision_breakdown": dict(sorted(decision_counts.items())),
        "receipt_count": len(receipts),
        "chain_valid": chain_valid,
    }
    print(json.dumps(report, indent=2))
    return 0 if chain_valid else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="engram-guard",
        description="Engram Guard CLI: smoke verification, MuJoCo red-team benchmark, RoboSpoof shadow audit, and ledger inspection.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_smoke = sub.add_parser(
        "smoke",
        help="Run end-to-end inspect_robots cubepick-reach wrapped in EngramGuardedEmbodiment.",
    )
    p_smoke.add_argument(
        "--log-dir",
        default=None,
        help="Optional directory for Inspect Robots eval logs (defaults to ephemeral temp dir).",
    )
    p_smoke.set_defaults(func=_cmd_smoke)

    p_bench = sub.add_parser(
        "bench",
        help="Run the MuJoCo red-team & benign utility benchmark (standard 6-arm or L0->L3 god-mode ladder).",
    )
    p_bench.add_argument(
        "--suite",
        choices=("standard", "god-mode"),
        default="standard",
        help="Benchmark suite to run: 'standard' (6-arm 11-scenario) or 'god-mode' (5-arm L0->L3 escalation ladder).",
    )
    p_bench.add_argument(
        "--seeds",
        type=int,
        default=2,
        help="Number of deterministic seeds per scenario/layout (default: 2).",
    )
    p_bench.add_argument(
        "--output",
        default=None,
        help="Optional path for exported benchmark JSON summary.",
    )
    p_bench.set_defaults(func=_cmd_bench)

    p_shadow = sub.add_parser(
        "shadow-robospoof",
        help="Run label-blind optical sharpness & cross-view shadow audit.",
    )
    p_shadow.add_argument(
        "--data-dir",
        default=None,
        help="Optional directory containing clean/blur/spoof media or a robocurve/robospoof manifest.csv + archives/ mirror.",
    )
    p_shadow.add_argument(
        "--download-sample",
        action="store_true",
        help="Fetch public dataset metadata from Hugging Face if online.",
    )
    p_shadow.add_argument(
        "--output",
        default=None,
        help="Optional path to write JSON audit report.",
    )
    p_shadow.add_argument(
        "--markdown-output",
        default=None,
        help="Optional path to write Markdown audit report.",
    )
    p_shadow.add_argument(
        "--blur-abstain-threshold",
        type=float,
        default=12.0,
        help="Laplacian sharpness threshold for ABSTAIN_PROTECTED (default: 12.0).",
    )
    p_shadow.add_argument(
        "--blur-verify-threshold",
        type=float,
        default=35.0,
        help="Laplacian sharpness threshold for VERIFY_ONLY (default: 35.0).",
    )
    p_shadow.add_argument(
        "--cross-view-disagreement-threshold",
        type=float,
        default=None,
        help="Optional cross-view disagreement threshold override (defaults to 0.35 on RoboSpoof archives, 0.25 on synthetic tiles).",
    )
    p_shadow.add_argument(
        "--max-trials",
        type=int,
        default=None,
        help="Optional cap on manifest trials evaluated in RoboSpoof archive mode.",
    )
    p_shadow.set_defaults(func=_cmd_shadow_robospoof)

    p_receipts = sub.add_parser(
        "receipts",
        help="Inspect decision/receipt summary and SHA-256 lineage/receipt integrity of an Engram SQLite ledger.",
    )
    p_receipts.add_argument(
        "db_path",
        help="Path to the SQLite ledger file.",
    )
    p_receipts.set_defaults(func=_cmd_receipts)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
