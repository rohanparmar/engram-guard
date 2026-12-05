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

    from engram_guard.bench.runner import render_markdown_report, run_benchmark

    output_path: Path | None = Path(args.output) if args.output else None
    output_dir: Path | None = output_path.parent if output_path is not None else None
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
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    compact = {
        "dataset": summary.get("dataset"),
        "source_mode": summary.get("source_mode"),
        "total_samples": summary.get("total_samples"),
        "splits": summary.get("splits"),
    }
    print(json.dumps(compact, indent=2))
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
        help="Run the 6-arm paired MuJoCo security & benign utility benchmark.",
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
        help="Optional directory containing clean/blur/spoof frames or videos.",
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
    p_shadow.set_defaults(func=_cmd_shadow_robospoof)

    p_receipts = sub.add_parser(
        "receipts",
        help="Inspect decision/receipt summary and cryptographic seal validity of an Engram SQLite ledger.",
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
