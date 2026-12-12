"""Layer 1 Evaluator: Automated schema, budget, cap, eligibility, and as_of cutoff-leakage auditor."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config.settings import Settings, get_settings
from tools.verification_tools import verify_plan_against_db


JSON_COLUMNS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)


@dataclass
class AuditResult:
    """Structured Layer 1 verdict for a single case_id."""

    case_id: str
    status: str  # PASS | WARN | FAIL
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    trace_present: bool = False


class CutoffLeakageIndex:
    """Lookup index of report/delivery/comparison dates across SQLite tables for leakage auditing."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._dates_by_source: dict[str, list[str]] = self._load_source_dates()

    def _load_source_dates(self) -> dict[str, list[str]]:
        mapping: dict[str, list[str]] = {}
        queries = [
            ("outcome_reports", "SELECT report_id AS sid, reported_on AS dt FROM outcome_reports"),
            ("secondary_reports", "SELECT report_id AS sid, reported_on AS dt FROM secondary_reports"),
            ("ad_limits", "SELECT limit_id AS sid, reported_on AS dt FROM ad_limits"),
            ("ab_tests", "SELECT comparison_id AS sid, reported_on AS dt FROM ab_tests"),
            ("delivery_report", "SELECT delivery_id AS sid, delivery_date AS dt FROM delivery_report"),
            ("video_segment_metrics", "SELECT segment_report_id AS sid, reported_on AS dt FROM video_segment_metrics"),
        ]
        for db_name, sql in queries:
            db_path = self.settings.db_paths[db_name]
            if not db_path.exists():
                continue
            conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
            try:
                for sid, dt in conn.execute(sql).fetchall():
                    if sid and dt:
                        mapping.setdefault(str(sid), []).append(str(dt))
            finally:
                conn.close()
        return mapping

    def check_source_id(self, source_id: str, as_of: str) -> str | None:
        """Return an error string if all dates for source_id are strictly after as_of."""
        dates = self._dates_by_source.get(source_id)
        if not dates:
            return None
        if min(dates) > as_of:
            return f"Cutoff leakage: cited '{source_id}' earliest date {min(dates)} > as_of {as_of}."
        return None


def audit_csv_row(
    csv_row: dict[str, str],
    request_row: dict[str, Any],
    leakage_index: CutoffLeakageIndex,
    settings: Settings | None = None,
) -> AuditResult:
    """Run all Layer 1 deterministic checks on one output.csv row against request_row and SQLite DBs."""
    cfg = settings or get_settings()
    case_id = str(request_row["case_id"])
    as_of = str(request_row["as_of"])
    violations: list[str] = []
    warnings: list[str] = []

    if csv_row.get("case_id") != case_id:
        violations.append(f"Row case_id '{csv_row.get('case_id')}' != '{case_id}'.")

    parsed_cols: dict[str, Any] = {}
    for col in JSON_COLUMNS:
        raw = csv_row.get(col, "")
        if "\n" in raw or "\r" in raw:
            violations.append(f"{col} contains newline characters; must be compact single-line JSON.")
        try:
            val = json.loads(raw)
            if not isinstance(val, list):
                violations.append(f"{col} must be a JSON array, got {type(val).__name__}.")
            parsed_cols[col] = val
        except json.JSONDecodeError as exc:
            violations.append(f"{col} invalid JSON: {exc}")
            parsed_cols[col] = []

    try:
        unalloc_val = float(csv_row.get("unallocated_budget_usd", ""))
    except ValueError:
        violations.append("unallocated_budget_usd is not a valid number.")
        unalloc_val = -1.0

    # Reconstruct plan dict to reuse verify_plan_against_db
    if not violations:
        plan_dict = {
            "case_id": csv_row["case_id"],
            "allocations": parsed_cols["allocations_json"],
            "unallocated_budget_usd": unalloc_val,
            "decision_metrics": parsed_cols["decision_metrics_json"],
            "creative_recommendations": parsed_cols["creative_recommendations_json"],
            "comparisons": parsed_cols["comparisons_json"],
            "evidence_refs": parsed_cols["evidence_refs_json"],
            "rationale": csv_row.get("rationale", ""),
        }
        db_audit = verify_plan_against_db(
            plan_data=plan_dict,
            case_id=case_id,
            as_of=as_of,
            budget_usd=float(request_row["budget_usd"]),
            secondary_metric=str(request_row["secondary_metric"]),
            secondary_operator=str(request_row["secondary_operator"]),
            secondary_limit_pct=float(request_row["secondary_limit_pct"]),
        )
        violations.extend(db_audit.get("violations", []))
        warnings.extend(db_audit.get("warnings", []))

    # Cutoff leakage & provenance checks on evidence_refs_json
    refs = parsed_cols.get("evidence_refs_json", [])
    if not refs:
        warnings.append("evidence_refs_json is empty; expected grounded source citations.")
    for ref in refs:
        if isinstance(ref, dict) and ref.get("source_id"):
            leak = leakage_index.check_source_id(str(ref["source_id"]), as_of)
            if leak:
                violations.append(leak)

    trace_path = cfg.traces_dir / f"{case_id}.json"
    trace_present = trace_path.exists()
    if not trace_present:
        warnings.append(f"Scored agent trace missing at {trace_path.name}.")

    if violations:
        status = "FAIL"
    elif warnings:
        status = "WARN"
    else:
        status = "PASS"

    return AuditResult(
        case_id=case_id,
        status=status,
        violations=violations,
        warnings=warnings,
        trace_present=trace_present,
    )
