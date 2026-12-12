"""Evaluator CLI runner generating evaluation/evaluation.md and evaluation/usage_report.md."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config.settings import Settings, estimate_cost_usd, get_settings, normalize_model_name
from evaluation.audit import AuditResult, CutoffLeakageIndex, audit_csv_row
from evaluation.judge import judge_case_with_llm


def _load_csv_map(path: Path, key_col: str = "case_id") -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return {row[key_col]: row for row in csv.DictReader(f)}


def _load_trace_summary(traces_dir: Path, case_id: str) -> dict[str, Any]:
    tp = traces_dir / f"{case_id}.json"
    if not tp.exists():
        return {"trace_found": False}
    try:
        data = json.loads(tp.read_text(encoding="utf-8"))
        return {
            "trace_found": True,
            "elapsed_sec": data.get("elapsed_sec"),
            "repair_used": data.get("repair_used"),
            "task_count": len(data.get("task_outputs", [])),
        }
    except Exception:
        return {"trace_found": False}


def generate_usage_report(usage_summary_path: Path, report_path: Path) -> None:
    """Generate evaluation/usage_report.md with per-model breakdowns and overall totals."""
    if not usage_summary_path.exists():
        report_path.write_text(
            "# Token Usage and Cost Analysis\n\nNo usage summary found for this run.\n",
            encoding="utf-8",
        )
        return

    summary = json.loads(usage_summary_path.read_text(encoding="utf-8"))
    per_case: list[dict[str, Any]] = summary.get("per_case_usage", [])
    n_req = max(1, len(per_case))

    by_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    )

    for rec in per_case:
        llm_m = normalize_model_name(str(rec.get("llm_model", "gemini-2.5-flash")))
        by_model[llm_m]["calls"] += int(rec.get("llm_calls", 0) or 0)
        by_model[llm_m]["input_tokens"] += int(rec.get("llm_input_tokens", 0) or 0)
        by_model[llm_m]["output_tokens"] += int(rec.get("llm_output_tokens", 0) or 0)
        by_model[llm_m]["cost_usd"] += float(rec.get("llm_cost_usd", 0.0) or 0.0)

        vlm_calls = int(rec.get("vlm_calls", 0) or 0)
        if vlm_calls > 0 or int(rec.get("vlm_input_tokens", 0) or 0) > 0:
            vlm_m = normalize_model_name(str(rec.get("vlm_model", "gemini-2.5-flash")))
            by_model[vlm_m]["calls"] += vlm_calls
            by_model[vlm_m]["input_tokens"] += int(rec.get("vlm_input_tokens", 0) or 0)
            by_model[vlm_m]["output_tokens"] += int(rec.get("vlm_output_tokens", 0) or 0)
            by_model[vlm_m]["cost_usd"] += float(rec.get("vlm_cost_usd", 0.0) or 0.0)

    total_calls = sum(m["calls"] for m in by_model.values())
    total_in = sum(m["input_tokens"] for m in by_model.values())
    total_out = sum(m["output_tokens"] for m in by_model.values())
    total_tokens = total_in + total_out
    total_cost = sum(m["cost_usd"] for m in by_model.values())
    if total_cost == 0.0 and total_tokens > 0:
        total_cost = sum(
            estimate_cost_usd(m, d["input_tokens"], d["output_tokens"])
            for m, d in by_model.items()
        )

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Run Tag:** `{summary.get('run_tag', 'scored')}`",
        f"- **Requests Completed:** {len(per_case)}",
        f"- **Total Wall Time:** {summary.get('elapsed_wall_sec', 0)}s",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name, d in sorted(by_model.items()):
        m_tot = d["input_tokens"] + d["output_tokens"]
        lines.append(
            f"| Google Gemini | `{model_name}` | {d['calls']:,} | {d['input_tokens']:,} | "
            f"{d['output_tokens']:,} | {m_tot:,} | ${d['cost_usd']:.4f} |"
        )

    lines.extend([
        "",
        "## Overall Totals & Per-Request Averages",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total Model Calls | {total_calls:,} |",
        f"| Total Input Tokens | {total_in:,} |",
        f"| Total Output Tokens | {total_out:,} |",
        f"| Total Tokens | {total_tokens:,} |",
        f"| Average Tokens per Request | {total_tokens / n_req:,.1f} |",
        f"| Estimated Total Cost (USD) | ${total_cost:.4f} |",
        f"| Estimated Cost per Request (USD) | ${total_cost / n_req:.6f} |",
        "",
    ])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def generate_evaluation_md(
    results: list[dict[str, Any]],
    report_path: Path,
    run_tag: str,
) -> None:
    """Write evaluation/evaluation.md with summary counts and one verdict per case_id."""
    counts = defaultdict(int)
    for r in results:
        counts[r["final_verdict"]] += 1

    lines = [
        "# Campaign Agent Evaluation Report",
        "",
        f"- **Run Tag:** `{run_tag}`",
        f"- **Total Cases Evaluated:** {len(results)}",
        f"- **PASS:** {counts['PASS']} | **WARN:** {counts['WARN']} | **FAIL:** {counts['FAIL']}",
        "",
        "## Per-Case Verdicts",
        "",
        "| `case_id` | Layer 1 Audit | Layer 2 Judge | Final Verdict | Evidence / Reasoning / Decision Summary |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in results:
        summary = r["summary"].replace("\n", " ").replace("|", "/")
        lines.append(
            f"| `{r['case_id']}` | {r['layer1_status']} | {r['layer2_status']} | "
            f"**{r['final_verdict']}** | {summary} |"
        )
    lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Two-Layer Evaluator over generated campaign plans.")
    parser.add_argument("--sample", action="store_true", help="Evaluate sample run instead of scored output.csv.")
    parser.add_argument("--skip-judge", action="store_true", help="Run Layer 1 deterministic audit only.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent workers for LLM Judge.")
    parser.add_argument("--csv", type=str, default="", help="Optional override path to predictions CSV.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings: Settings = get_settings()
    settings.ensure_runtime_dirs()

    run_tag = "sample" if args.sample else "scored"
    req_path = (
        settings.dataset_dir / "sample_marketing_requests.csv"
        if args.sample
        else settings.dataset_dir / "marketing_requests.csv"
    )
    pred_path = (
        Path(args.csv).resolve()
        if args.csv
        else (settings.code_dir / ".runtime" / "sample_output_pred.csv" if args.sample else settings.output_csv_path)
    )
    if not pred_path.exists():
        print(f"ERROR: Predictions CSV not found at {pred_path}", file=sys.stderr)
        return 1

    with req_path.open("r", encoding="utf-8", newline="") as f:
        requests = list(csv.DictReader(f))
    preds = _load_csv_map(pred_path)
    leakage_index = CutoffLeakageIndex(settings)

    layer1_results: dict[str, AuditResult] = {}
    for req in requests:
        cid = req["case_id"]
        if cid not in preds:
            layer1_results[cid] = AuditResult(
                case_id=cid,
                status="FAIL",
                violations=[f"Missing row for {cid} in {pred_path.name}."],
            )
        else:
            layer1_results[cid] = audit_csv_row(preds[cid], req, leakage_index, settings)

    layer2_results: dict[str, dict[str, Any]] = {}
    if not args.skip_judge and settings.gemini_api_key:
        def _eval_one(req: dict[str, str]) -> tuple[str, dict[str, Any]]:
            cid = req["case_id"]
            if cid not in preds:
                return cid, {"verdict": "FAIL", "reason": "Missing prediction row."}
            l1 = layer1_results[cid]
            audit_dict = {"status": l1.status, "violations": l1.violations, "warnings": l1.warnings}
            trace_sum = _load_trace_summary(settings.traces_dir, cid)
            return cid, judge_case_with_llm(req, preds[cid], audit_dict, trace_sum, settings)

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(_eval_one, req): req["case_id"] for req in requests}
            for fut in as_completed(futs):
                cid = futs[fut]
                try:
                    _, jres = fut.result()
                    layer2_results[cid] = jres
                except Exception as exc:
                    layer2_results[cid] = {"verdict": "WARN", "reason": f"Judge error: {exc}"}

    combined: list[dict[str, Any]] = []
    for req in requests:
        cid = req["case_id"]
        l1 = layer1_results[cid]
        l2 = layer2_results.get(cid)
        l2_status = l2.get("verdict", "SKIPPED") if l2 else "SKIPPED"

        if l1.status == "FAIL" or l2_status == "FAIL":
            final_v = "FAIL"
        elif l1.status == "WARN" or l2_status == "WARN":
            final_v = "WARN"
        else:
            final_v = "PASS"

        parts: list[str] = []
        if l1.violations:
            parts.append("L1 Violations: " + "; ".join(l1.violations))
        if l1.warnings:
            parts.append("L1 Warnings: " + "; ".join(l1.warnings))
        if l2 and l2.get("reason"):
            parts.append("Judge: " + str(l2["reason"]))
        if not parts:
            parts.append("All cutoff, cap, budget, and provenance checks passed.")

        combined.append({
            "case_id": cid,
            "layer1_status": l1.status,
            "layer2_status": l2_status,
            "final_verdict": final_v,
            "summary": " | ".join(parts),
        })

    eval_md_path = settings.evaluation_dir / "evaluation.md"
    usage_md_path = settings.evaluation_dir / "usage_report.md"
    usage_summary_path = settings.checkpoint_dir / f"{run_tag}_usage_summary.json"

    generate_evaluation_md(combined, eval_md_path, run_tag)
    generate_usage_report(usage_summary_path, usage_md_path)
    print(f"Wrote {eval_md_path} ({len(combined)} cases) and {usage_md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
