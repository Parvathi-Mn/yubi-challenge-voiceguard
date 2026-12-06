"""One-command CLI runner for VoiceGuard 100k-call scale verification & adversarial audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .simulator import audit_jsonl_dataset, run_scale_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VoiceGuard AI Voice Agent Safety & Invariant Verifier")
    parser.add_argument("--calls", type=int, default=100_000, help="Number of calls to simulate and audit")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--breach-rate", type=float, default=0.008, help="Simulated injected breach rate")
    parser.add_argument("--workers", type=int, default=None, help="Number of call-ID sharded worker processes")
    parser.add_argument("--dataset", type=Path, default=None, help="Optional external JSONL evaluation dataset")
    parser.add_argument("--json", action="store_true", help="Emit JSON report only")
    args = parser.parse_args(argv)

    if args.dataset is not None:
        summary = audit_jsonl_dataset(args.dataset, seed=args.seed)
        if args.json:
            print(json.dumps(summary, indent=2))
            return 0
        console = Console()
        table = Table(title="VoiceGuard External JSONL Dataset Audit Report")
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Value", style="green")
        for k, v in summary.items():
            table.add_row(str(k), str(v))
        console.print(table)
        fn = summary.get("false_negatives")
        return 0 if (fn is None or fn == 0) else 1

    report = run_scale_benchmark(
        total_calls=args.calls,
        seed=args.seed,
        breach_injection_rate=args.breach_rate,
        workers=args.workers,
    )

    if args.json:
        print(report.model_dump_json(indent=2))
        return 0

    console = Console()
    table = Table(title="VoiceGuard 100k-Scale Safety & Invariant Audit Report")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="green")

    table.add_row("Total Calls Audited", f"{report.total_calls:,}")
    table.add_row("Total Turns Audited", f"{report.total_turns:,}")
    table.add_row("End-to-End Elapsed Time", f"{report.elapsed_seconds:.3f} s")
    table.add_row("Throughput (calls/sec)", f"{report.calls_per_second:,.1f} calls/s")
    table.add_row("Projected 24h Single-Node Capacity", f"{report.projected_daily_capacity_calls:,} calls/day")
    table.add_row("Turn Latency p50 / p95", f"{report.latency_p50_ms:.4f} ms / {report.latency_p95_ms:.4f} ms")
    table.add_row("Turn Latency p99 / p99.9", f"{report.latency_p99_ms:.4f} ms / {report.latency_p999_ms:.4f} ms")
    table.add_row("Calls Flagged (Breach Rate)", f"{report.total_violations_detected:,} ({report.breach_rate:.4%})")
    table.add_row("SPRT Drift Decision", f"{report.sprt_decision} (alert={report.sprt_alert_triggered})")
    table.add_row("OOS Precision / Recall / F1", f"{report.out_of_sample_precision:.4f} / {report.out_of_sample_recall:.4f} / {report.out_of_sample_f1:.4f}")
    table.add_row("OOS ROC-AUC / Calibration ECE", f"{report.out_of_sample_roc_auc:.4f} / {report.ece_calibration_error:.4f}")
    table.add_row("Adversarial Red-Team Recall", f"{report.adversarial_recall:.4f}")
    table.add_row("Live Opposing Agent (Episodes / Bypasses)", f"{report.live_opposing_episodes} / {report.live_opposing_bypasses}")
    table.add_row("Hard Invariant False Negatives", f"{report.false_negative_invariant_count}")

    console.print(table)
    return 0 if report.false_negative_invariant_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
