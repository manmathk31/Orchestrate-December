"""Deterministic constraint & math verification tool for Agent 3 self-checking and Evaluator Layer 1."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Callable

from pydantic import ValidationError

try:
    from crewai.tools import tool
except ImportError:
    def tool(name: str | None = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            fn.tool_name = name or fn.__name__
            return fn
        return decorator

from schemas.models import CampaignPlanOutput
from tools.retrieval_tools import get_repo


def verify_plan_against_db(
    plan_data: dict[str, Any] | str,
    case_id: str,
    as_of: str,
    budget_usd: float,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
) -> dict[str, Any]:
    """Validate a candidate CampaignPlanOutput against schema, budget, eligibility, caps, and secondary limits."""
    violations: list[str] = []
    warnings: list[str] = []

    if isinstance(plan_data, str):
        try:
            raw_obj = json.loads(plan_data)
        except json.JSONDecodeError as exc:
            return {"valid": False, "violations": [f"Invalid JSON string: {exc}"], "warnings": []}
    else:
        raw_obj = plan_data

    try:
        plan = CampaignPlanOutput.model_validate(raw_obj)
    except ValidationError as exc:
        return {"valid": False, "violations": [f"Pydantic schema validation failed: {exc}"], "warnings": []}

    if plan.case_id != case_id:
        violations.append(f"case_id mismatch: plan has '{plan.case_id}', expected '{case_id}'.")

    # 1. Budget reconciliation
    alloc_sum = sum(a.allocation_usd for a in plan.allocations)
    total_accounted = alloc_sum + plan.unallocated_budget_usd
    if abs(total_accounted - budget_usd) > 1e-2:
        violations.append(
            f"Budget mismatch: allocations ({alloc_sum}) + unallocated ({plan.unallocated_budget_usd}) "
            f"= {total_accounted}, expected {budget_usd}."
        )

    repo = get_repo()
    scopes = {s["scope_id"]: s for s in repo.get_case_scopes(case_id, include_peer_scopes=False)}
    scope_ids = list(scopes.keys())

    # 2. Scope eligibility & scope-level spend caps
    spend_by_scope: dict[str, float] = defaultdict(float)
    spend_by_ad_scope: dict[tuple[str, str], float] = defaultdict(float)
    for alloc in plan.allocations:
        sid = alloc.scope.scope_id
        aid = alloc.ad_variant_id
        spend_by_scope[sid] += alloc.allocation_usd
        spend_by_ad_scope[(sid, aid)] += alloc.allocation_usd

        if sid not in scopes:
            violations.append(f"Allocated scope '{sid}' does not belong to case '{case_id}'.")
            continue
        if scopes[sid].get("eligible") != 1:
            violations.append(f"Allocated scope '{sid}' is not eligible (eligible={scopes[sid].get('eligible')}).")

    for sid, total_sid_spend in spend_by_scope.items():
        if sid in scopes and scopes[sid].get("max_spend_usd") is not None:
            cap = float(scopes[sid]["max_spend_usd"])
            if total_sid_spend - cap > 1e-2:
                violations.append(
                    f"Scope cap exceeded for '{sid}': allocated {total_sid_spend} > max_spend_usd {cap}."
                )

    # 3. Ad limits visible on or before as_of
    ad_limits = repo.get_ad_limits(scope_ids, as_of)
    latest_limit_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for lim in ad_limits:
        key = (lim["scope_id"], lim["ad_id"])
        if key not in latest_limit_by_pair:
            latest_limit_by_pair[key] = lim

    for (sid, aid), spent in spend_by_ad_scope.items():
        lim = latest_limit_by_pair.get((sid, aid))
        if lim and lim.get("max_spend_usd") is not None:
            max_sp = float(lim["max_spend_usd"])
            if spent - max_sp > 1e-2:
                violations.append(
                    f"Ad limit exceeded for ({aid}, {sid}): allocated {spent} > max_spend_usd {max_sp} "
                    f"({lim.get('limit_id')}: {lim.get('reason')})."
                )

    # 4. Secondary metric compliance against settled & pending reports by as_of
    deliveries = repo.get_deliveries(scope_ids, as_of)
    deliv_pair_map: dict[tuple[str, str], list[str]] = defaultdict(list)
    for d in deliveries:
        deliv_pair_map[(d["scope_id"], d["ad_id"])].append(d["delivery_id"])

    sec_reports = repo.get_latest_secondary_reports([d["delivery_id"] for d in deliveries], as_of)
    sec_by_deliv: dict[str, dict[str, Any]] = {}
    for sr in sec_reports:
        if sr["metric"] == secondary_metric:
            sec_by_deliv[sr["delivery_id"]] = sr

    for (sid, aid), spent in spend_by_ad_scope.items():
        if spent <= 0:
            continue
        dids = deliv_pair_map.get((sid, aid), [])
        matching_reports = [sec_by_deliv[did] for did in dids if did in sec_by_deliv]
        if not matching_reports:
            warnings.append(f"No secondary report found for allocated ({aid}, {sid}) by {as_of}.")
            continue
        # Pool settled denominators/numerators across deliveries for this (ad, scope)
        if any(r["numerator"] is None for r in matching_reports):
            warnings.append(
                f"Allocated ({aid}, {sid}) has pending secondary report(s) at {as_of}; verify justification."
            )
            continue
        total_num = sum(int(r["numerator"]) for r in matching_reports)
        total_den = sum(int(r["denominator"]) for r in matching_reports)
        if total_den > 0:
            rate_pct = (total_num / total_den) * 100.0
            fails = (
                (secondary_operator == "<=" and rate_pct > secondary_limit_pct + 1e-6)
                or (secondary_operator == ">=" and rate_pct < secondary_limit_pct - 1e-6)
            )
            if fails:
                violations.append(
                    f"Secondary limit violated for allocated ({aid}, {sid}): "
                    f"{secondary_metric}={rate_pct:.2f}% fails {secondary_operator} {secondary_limit_pct}%."
                )

    # 5. Consistency checks inside decision_metrics_json & comparisons_json
    for dm in plan.decision_metrics:
        if dm.secondary.status == "pending" and (dm.secondary.value is not None or dm.secondary.meets_limit is not None):
            violations.append(
                f"Pending secondary metric for ({dm.ad_variant_id}, {dm.scope.scope_id}) must have value=null and meets_limit=null."
            )
    for comp in plan.comparisons:
        if comp.estimated_cost_usd is not None and comp.available_for_test_usd is not None:
            expected_fits = comp.estimated_cost_usd <= comp.available_for_test_usd + 1e-6
            if comp.fits_budget is not None and comp.fits_budget != expected_fits:
                violations.append(
                    f"Comparison fits_budget={comp.fits_budget} contradicts "
                    f"estimated_cost_usd={comp.estimated_cost_usd} vs available={comp.available_for_test_usd}."
                )

    return {
        "valid": len(violations) == 0,
        "allocated_usd": round(alloc_sum, 2),
        "unallocated_budget_usd": round(plan.unallocated_budget_usd, 2),
        "violations": violations,
        "warnings": warnings,
    }


@tool("verify_plan_constraints")
def verify_plan_constraints_tool(
    plan_json: str,
    case_id: str,
    as_of: str,
    budget_usd: float,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
) -> str:
    """Verify a candidate CampaignPlanOutput JSON against budget reconciliation, scope eligibility,
    scope/ad caps, secondary metric limits, and Pydantic schema rules before finalizing."""
    result = verify_plan_against_db(
        plan_data=plan_json,
        case_id=case_id,
        as_of=as_of,
        budget_usd=budget_usd,
        secondary_metric=secondary_metric,
        secondary_operator=secondary_operator,
        secondary_limit_pct=secondary_limit_pct,
    )
    return json.dumps(result, ensure_ascii=False, indent=2)
