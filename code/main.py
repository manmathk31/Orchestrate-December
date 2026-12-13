"""CLI entrypoint and concurrent batch runner for the Marketing Campaign Decision Agent."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Ensure `code/` is on sys.path whether invoked as `python code/main.py` or `python main.py`
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config.settings import Settings, get_settings
from crew.campaign_crew import run_campaign_case
from schemas.models import OUTPUT_CSV_COLUMNS


def load_requests(csv_path: Path) -> list[dict[str, Any]]:
    """Read marketing requests CSV into a list of row dicts."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_checkpoints(checkpoint_path: Path) -> dict[str, dict[str, Any]]:
    """Load completed case records from a JSONL checkpoint file."""
    completed: dict[str, dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return completed
    with checkpoint_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cid = rec.get("case_id")
                if cid and "csv_row" in rec:
                    completed[cid] = rec
            except json.JSONDecodeError:
                continue
    return completed


def write_output_csv(output_path: Path, ordered_rows: list[dict[str, str]]) -> None:
    """Write output.csv with exact schema header, UTF-8 encoding, and LF line endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=OUTPUT_CSV_COLUMNS,
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in ordered_rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the CrewAI + Gemini Flash Marketing Campaign Decision Agent."
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against dataset/sample_marketing_requests.csv instead of marketing_requests.csv.",
    )
    parser.add_argument(
        "--cases",
        type=str,
        default="",
        help="Optional comma-separated list of case_ids to run (e.g., case_01,case_13).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional maximum number of requests to process (0 = all).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of concurrent worker threads (defaults to MAX_WORKERS in settings).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip case_ids already saved in the JSONL checkpoint file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional custom output CSV path.",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Export output.csv and usage summary from existing checkpoints without making API calls.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings: Settings = get_settings()
    settings.ensure_runtime_dirs()

    if not args.export_only and not settings.llm_api_key:
        print(
            "ERROR: No LLM API key set. Copy code/.env.example to code/.env and set GEMINI_API_KEY or LLM_API_KEY.",
            file=sys.stderr,
        )
        return 1

    input_csv = (
        settings.dataset_dir / "sample_marketing_requests.csv"
        if args.sample
        else settings.dataset_dir / "marketing_requests.csv"
    )
    run_tag = "sample" if args.sample else "scored"
    default_out = (
        settings.code_dir / ".runtime" / "sample_output_pred.csv"
        if args.sample
        else settings.output_csv_path
    )
    output_path = Path(args.output).resolve() if args.output else default_out
    checkpoint_path = settings.checkpoint_dir / f"{run_tag}_checkpoints.jsonl"
    usage_path = settings.checkpoint_dir / f"{run_tag}_usage_summary.json"

    requests = load_requests(input_csv)
    if args.cases:
        wanted = {c.strip() for c in args.cases.split(",") if c.strip()}
        requests = [r for r in requests if r["case_id"] in wanted]
    if args.limit and args.limit > 0:
        requests = requests[: args.limit]

    if not requests:
        print("No matching requests to process.")
        return 0

    completed = load_checkpoints(checkpoint_path) if args.resume else {}
    if not args.resume and checkpoint_path.exists() and not args.cases and not args.limit:
        # Fresh full run: start a clean checkpoint file
        checkpoint_path.unlink()
        completed = {}

    pending_requests = [] if args.export_only else [r for r in requests if r["case_id"] not in completed]
    max_workers = args.workers if args.workers > 0 else settings.max_workers

    print(
        f"[{run_tag}] Total requests: {len(requests)} | "
        f"Resumed: {len(completed)} | To run: {len(pending_requests)} | Workers: {max_workers}"
    )

    write_lock = threading.Lock()
    failures: list[tuple[str, str]] = []
    t_start = time.perf_counter()

    def _process_one(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        cid = row["case_id"]
        res = run_campaign_case(row, settings=settings)
        record = {
            "case_id": cid,
            "csv_row": res["plan"].to_csv_row(),
            "audit": res["audit"],
            "usage": res["usage"],
            "trace_path": res["trace_path"],
        }
        with write_lock:
            with checkpoint_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(record, ensure_ascii=False) + "\n")
        return cid, record

    if pending_requests:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {pool.submit(_process_one, row): row["case_id"] for row in pending_requests}
            done_count = 0
            for fut in as_completed(future_map):
                cid = future_map[fut]
                done_count += 1
                try:
                    _, rec = fut.result()
                    completed[cid] = rec
                    valid_flag = rec["audit"].get("valid", False)
                    cost = rec["usage"].get("total_cost_usd", 0.0)
                    print(
                        f"  ({done_count}/{len(pending_requests)}) {cid}: "
                        f"valid={valid_flag}, cost=${cost:.5f}"
                    )
                except Exception as exc:
                    failures.append((cid, str(exc)))
                    print(f"  ({done_count}/{len(pending_requests)}) {cid}: FAILED - {exc}", file=sys.stderr)

    # Assemble CSV in exact input order for all completed cases
    ordered_rows: list[dict[str, str]] = []
    missing_cases: list[str] = []
    for req in requests:
        cid = req["case_id"]
        if cid in completed:
            ordered_rows.append(completed[cid]["csv_row"])
        else:
            missing_cases.append(cid)

    if ordered_rows:
        write_output_csv(output_path, ordered_rows)
        print(f"Wrote {len(ordered_rows)} rows to {output_path}")

    # Persist aggregated usage telemetry for evaluation/usage_report.md
    usage_records = [completed[r["case_id"]]["usage"] for r in requests if r["case_id"] in completed]
    usage_summary = {
        "run_tag": run_tag,
        "total_requests_completed": len(usage_records),
        "elapsed_wall_sec": round(time.perf_counter() - t_start, 2),
        "per_case_usage": usage_records,
    }
    usage_path.write_text(json.dumps(usage_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if failures or missing_cases:
        print(
            f"Completed with {len(failures)} failure(s) and {len(missing_cases)} missing case(s). "
            "Re-run with --resume to retry failed cases.",
            file=sys.stderr,
        )
        return 2

    print("All requested cases completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
