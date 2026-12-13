"""CrewAI sequential multi-agent orchestration, self-repair, token tracking, and trace persistence."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from agents import (
    build_crew_llm,
    create_budget_allocator_agent,
    create_creative_strategist_agent,
    create_evidence_analyst_agent,
)
from config.settings import Settings, estimate_cost_usd, get_settings
from schemas.models import CampaignPlanOutput
from tools.creative_tools import get_vlm_usage_tracker
from tools.retrieval_tools import build_case_performance_bundle, get_repo
from tools.verification_tools import verify_plan_against_db


def _extract_token_usage(crew_output: Any) -> dict[str, int]:
    """Safely extract CrewAI token_usage metrics across CrewAI versions."""
    usage = getattr(crew_output, "token_usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "successful_requests": 0}
    if isinstance(usage, dict):
        return {
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "total_tokens": int(usage.get("total_tokens", 0) or 0),
            "successful_requests": int(usage.get("successful_requests", 0) or 0),
        }
    return {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        "successful_requests": int(getattr(usage, "successful_requests", 0) or 0),
    }


def _parse_plan_output(crew_output: Any, case_id: str) -> CampaignPlanOutput:
    """Extract CampaignPlanOutput from CrewOutput.pydantic or fallback JSON parsing."""
    pyd = getattr(crew_output, "pydantic", None)
    if isinstance(pyd, CampaignPlanOutput):
        return pyd
    if pyd is not None and hasattr(pyd, "model_dump"):
        return CampaignPlanOutput.model_validate(pyd.model_dump())

    raw = str(getattr(crew_output, "raw", "") or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start : end + 1]
    data = json.loads(raw)
    data.setdefault("case_id", case_id)
    return CampaignPlanOutput.model_validate(data)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=20), reraise=True)
def _kickoff_with_retry(crew: Any) -> Any:
    return crew.kickoff()


def run_campaign_case(
    request_row: dict[str, Any],
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute the 3-agent CrewAI pipeline for a single marketing request row.

    Returns a dictionary containing:
      - plan: CampaignPlanOutput
      - audit: verify_plan_against_db result
      - usage: LLM + VLM token counts and estimated USD cost
      - trace_path: Path to saved JSON trace under code/traces/<case_id>.json
    """
    from crewai import Crew, Process, Task

    cfg = settings or get_settings()
    cfg.ensure_runtime_dirs()

    case_id = str(request_row["case_id"])
    campaign_id = str(request_row["campaign_id"])
    as_of = str(request_row["as_of"])
    decision_deadline = str(request_row.get("decision_deadline", ""))
    budget_usd = float(request_row["budget_usd"])
    objective = str(request_row["objective"])
    success_event = str(request_row["success_event"])
    outcome_value_usd = str(request_row.get("outcome_value_usd", ""))
    incentive_cost_usd = str(request_row.get("incentive_cost_usd", ""))
    secondary_metric = str(request_row["secondary_metric"])
    secondary_operator = str(request_row["secondary_operator"])
    secondary_limit_pct = float(request_row["secondary_limit_pct"])
    question = str(request_row["question"])

    t0 = time.perf_counter()
    vlm_before = get_vlm_usage_tracker().snapshot()

    # Pre-load as_of-filtered evidence context to eliminate redundant retrieval round-trips
    repo = get_repo()
    brief_data = repo.get_campaign_brief(campaign_id)
    perf_bundle = build_case_performance_bundle(
        case_id=case_id,
        campaign_id=campaign_id,
        as_of=as_of,
        success_event=success_event,
        secondary_metric=secondary_metric,
    )
    case_deliv_ids = [d["delivery_id"] for d in perf_bundle["deliveries"]]
    has_ab_tests = bool(repo.get_ab_tests_for_deliveries(case_deliv_ids, as_of))
    has_video_segments = bool(repo.get_video_segment_metrics(case_deliv_ids, as_of))
    has_media = any(a.get("media_files") for a in perf_bundle["campaign_ads"])
    mentions_peer = any(
        kw in question.lower() for kw in ("peer", "competitor", "benchmark", "similar")
    )

    llm = build_crew_llm(cfg)
    analyst = create_evidence_analyst_agent(llm)
    strategist = create_creative_strategist_agent(llm)
    allocator = create_budget_allocator_agent(llm)

    request_context = (
        f"Case ID: {case_id}\n"
        f"Campaign ID: {campaign_id}\n"
        f"Reporting Cutoff (as_of): {as_of}\n"
        f"Decision Deadline: {decision_deadline}\n"
        f"Remaining Budget (USD): {budget_usd}\n"
        f"Primary Objective: {objective}\n"
        f"Qualifying Success Event: {success_event}\n"
        f"Outcome Value USD: {outcome_value_usd or 'N/A'}\n"
        f"Incentive Cost USD: {incentive_cost_usd or 'N/A'}\n"
        f"Secondary Metric Limit: {secondary_metric} {secondary_operator} {secondary_limit_pct}%\n"
        f"Client Question:\n{question}\n"
    )

    evidence_task = Task(
        description=(
            "Analyze the pre-loaded as_of-filtered Campaign Brief and Case Performance Bundle below "
            "(no need to re-call get_campaign_brief or get_case_performance_bundle unless you need extra detail).\n"
            "Summarize: (a) eligible vs ineligible scopes and scope max_spend_usd; "
            "(b) ad_limits (max_spend_usd, remaining_capacity, reason); "
            "(c) per-(ad_id, scope_id) spend, qualifying outcomes, primary metric "
            f"({objective}), and secondary metric ({secondary_metric} {secondary_operator} {secondary_limit_pct}%) "
            "evaluated STRICTLY per (ad_id, scope_id) pair—never conflate a failure in one scope with another scope; "
            "(d) any pending reports with settles_on dates (NEVER treat pending null as 0); "
            "(e) any per-ad contribution/margin/forecast/test-cost terms from the client question.\n\n"
            f"Request Details:\n{request_context}\n"
            f"Campaign Brief:\n{json.dumps(brief_data, ensure_ascii=False)}\n\n"
            f"Performance Bundle (filtered <= {as_of}):\n{json.dumps(perf_bundle, ensure_ascii=False)}\n"
        ),
        expected_output=(
            "A complete structured evidence dossier listing every scope, ad_limit, delivery, "
            "confirmed vs pending primary/secondary metrics, financial terms, and exact source_ids."
        ),
        agent=analyst,
    )

    creative_tool_hints: list[str] = []
    if has_ab_tests:
        creative_tool_hints.append(
            f"- A/B tests exist for this case: call get_ab_tests_for_case(case_id='{case_id}', as_of='{as_of}') "
            "and check assignment_method before pooling multi-delivery arms."
        )
    else:
        creative_tool_hints.append("- No completed A/B tests exist in ab_tests.sqlite for this case; skip get_ab_tests_for_case.")

    if has_video_segments:
        creative_tool_hints.append(
            f"- Video segment metrics exist: call get_video_segment_metrics(case_id='{case_id}', as_of='{as_of}') "
            "and align timestamps with inspect_ad_creative."
        )
    else:
        creative_tool_hints.append("- No video_segment_metrics exist for this case; skip get_video_segment_metrics.")

    if has_media:
        creative_tool_hints.append(
            "- Call inspect_ad_creative(ad_id) ONLY for ad_ids whose visual/video/timestamp/copy details affect "
            "eligibility, creative recommendations, or test proposals."
        )
    if mentions_peer:
        creative_tool_hints.append(
            f"- Client question references peer/competitor benchmarks: call get_peer_benchmarks(campaign_id='{campaign_id}', as_of='{as_of}')."
        )
    else:
        creative_tool_hints.append("- Peer benchmarks are not requested; skip get_peer_benchmarks.")

    creative_task = Task(
        description=(
            "Review the Evidence Dossier and perform targeted creative & experimentation analysis:\n"
            + "\n".join(creative_tool_hints)
            + "\nIf the request does not ask for creative edits or a new test and no creative mismatch exists, "
            "state that clearly so creative_recommendations_json and comparisons_json remain [].\n\n"
            f"Request Details:\n{request_context}"
        ),
        expected_output=(
            "Focused creative inspection notes (with exact timestamps/copy/frames when applicable), completed A/B "
            "comparison findings (with pooling validity), and proposed test / creative recommendations if warranted."
        ),
        agent=strategist,
        context=[evidence_task],
    )

    allocation_task = Task(
        description=(
            "Synthesize the Evidence Dossier and Creative/A/B Strategy into the final CampaignPlanOutput.\n"
            "Rules:\n"
            f"- case_id MUST be '{case_id}'.\n"
            f"- sum(allocation_usd) + unallocated_budget_usd MUST equal {budget_usd}.\n"
            "- Only fund eligible scopes (eligible=1), respect scope max_spend_usd and ad_limits, "
            "evaluate secondary-limit compliance strictly per (ad_id, scope_id), and do NOT fund variants "
            "confirmed to fail the secondary limit or lacking confirmed support.\n"
            "- Maximize allocation up to the eligible forward cap min(case_scopes.max_spend_usd, ad_limits.max_spend_usd) "
            "of the best-performing compliant pairs until budget_usd is exhausted or all compliant capacity is filled. "
            "NEVER use historical delivery_report.spend_usd or unit ad_limits.remaining_capacity as the USD allocation cap, "
            "and NEVER include $0.00 entries in allocations_json (omit unallocated variants instead). "
            "Only leave unsupported or cap-excess budget in unallocated_budget_usd.\n"
            "- For analyzed comparisons in comparisons_json, arms MUST use exact arm_ids from ab_tests "
            "(e.g., ['arm_01', 'arm_02']). Leave creative_recommendations_json and comparisons_json as [] "
            "unless the request or evidence specifically calls for a creative edit/brief or A/B test.\n"
            "- In decision_metrics_json, include primary and secondary metrics for each relevant (ad, scope), "
            "setting pending value=null and meets_limit=null.\n"
            "- In evidence_refs_json, cite exact source_ids (case_id, scope_id, report_id, limit_id, "
            "comparison_id, segment_report_id, ad_id).\n"
            "- Call verify_plan_constraints BEFORE returning your final JSON to confirm zero violations.\n"
            f"Request Details:\n{request_context}"
        ),
        expected_output="Valid CampaignPlanOutput JSON matching the output.csv contract with zero constraint violations.",
        agent=allocator,
        context=[evidence_task, creative_task],
        output_pydantic=CampaignPlanOutput,
    )

    crew = Crew(
        agents=[analyst, strategist, allocator],
        tasks=[evidence_task, creative_task, allocation_task],
        process=Process.sequential,
        verbose=False,
    )
    crew_output = _kickoff_with_retry(crew)
    plan = _parse_plan_output(crew_output, case_id)

    audit = verify_plan_against_db(
        plan_data=plan.model_dump(mode="json"),
        case_id=case_id,
        as_of=as_of,
        budget_usd=budget_usd,
        secondary_metric=secondary_metric,
        secondary_operator=secondary_operator,
        secondary_limit_pct=secondary_limit_pct,
    )

    repair_used = False
    repair_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "successful_requests": 0}
    if not audit["valid"]:
        repair_used = True
        repair_task = Task(
            description=(
                f"Your previous plan for {case_id} failed verify_plan_constraints with these violations:\n"
                f"{json.dumps(audit['violations'], indent=2)}\n\n"
                f"Previous plan:\n{plan.model_dump_json(indent=2)}\n\n"
                "Fix ALL violations, verify with verify_plan_constraints, and output the corrected CampaignPlanOutput."
            ),
            expected_output="Corrected CampaignPlanOutput with valid=true from verify_plan_constraints.",
            agent=allocator,
            output_pydantic=CampaignPlanOutput,
        )
        repair_crew = Crew(
            agents=[allocator],
            tasks=[repair_task],
            process=Process.sequential,
            verbose=False,
        )
        repair_output = _kickoff_with_retry(repair_crew)
        repair_tokens = _extract_token_usage(repair_output)
        plan = _parse_plan_output(repair_output, case_id)
        audit = verify_plan_against_db(
            plan_data=plan.model_dump(mode="json"),
            case_id=case_id,
            as_of=as_of,
            budget_usd=budget_usd,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
        )

    elapsed_sec = round(time.perf_counter() - t0, 3)
    llm_tokens = _extract_token_usage(crew_output)
    total_llm_in = llm_tokens["prompt_tokens"] + repair_tokens["prompt_tokens"]
    total_llm_out = llm_tokens["completion_tokens"] + repair_tokens["completion_tokens"]
    total_llm_calls = llm_tokens["successful_requests"] + repair_tokens["successful_requests"]

    vlm_after = get_vlm_usage_tracker().snapshot()
    vlm_delta_calls = vlm_after["calls"] - vlm_before["calls"]
    vlm_delta_in = vlm_after["input_tokens"] - vlm_before["input_tokens"]
    vlm_delta_out = vlm_after["output_tokens"] - vlm_before["output_tokens"]

    llm_cost = estimate_cost_usd(cfg.llm_model, total_llm_in, total_llm_out)
    vlm_cost = estimate_cost_usd(cfg.vlm_model, vlm_delta_in, vlm_delta_out)

    usage_summary = {
        "llm_model": cfg.llm_model,
        "llm_calls": total_llm_calls,
        "llm_input_tokens": total_llm_in,
        "llm_output_tokens": total_llm_out,
        "llm_cost_usd": round(llm_cost, 6),
        "vlm_model": cfg.vlm_model,
        "vlm_calls": vlm_delta_calls,
        "vlm_cache_hits": vlm_after["cache_hits"] - vlm_before["cache_hits"],
        "vlm_input_tokens": vlm_delta_in,
        "vlm_output_tokens": vlm_delta_out,
        "vlm_cost_usd": round(vlm_cost, 6),
        "total_tokens": total_llm_in + total_llm_out + vlm_delta_in + vlm_delta_out,
        "total_cost_usd": round(llm_cost + vlm_cost, 6),
    }

    trace_payload = {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "as_of": as_of,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": elapsed_sec,
        "repair_used": repair_used,
        "task_outputs": [
            {
                "agent": getattr(t, "agent", None),
                "raw": str(getattr(t, "raw", "")),
            }
            for t in getattr(crew_output, "tasks_output", [])
        ],
        "audit": audit,
        "usage": usage_summary,
        "final_plan": plan.model_dump(mode="json"),
    }
    trace_path = cfg.traces_dir / f"{case_id}.json"
    trace_path.write_text(json.dumps(trace_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "plan": plan,
        "audit": audit,
        "usage": usage_summary,
        "trace_path": str(trace_path),
    }
