"""Specialized CrewAI agent definitions for marketing evidence, VLM creative strategy, and planning."""

from __future__ import annotations

from typing import Any

from config.settings import Settings, get_settings
from tools.creative_tools import inspect_ad_creative_tool
from tools.retrieval_tools import (
    get_ab_tests_for_case_tool,
    get_campaign_brief_tool,
    get_case_performance_bundle_tool,
    get_peer_benchmarks_tool,
    get_video_segment_metrics_tool,
)
from tools.verification_tools import verify_plan_constraints_tool


def build_crew_llm(settings: Settings | None = None, model_override: str | None = None) -> Any:
    """Construct a CrewAI LLM instance configured for Gemini, Groq, xAI/Grok, or OpenAI via LiteLLM."""
    from crewai import LLM

    cfg = settings or get_settings()
    model_name = model_override or cfg.llm_model
    api_key = cfg.gemini_api_key if model_name.startswith("gemini/") and cfg.gemini_api_key else cfg.llm_api_key
    if not api_key:
        raise RuntimeError("No LLM API key found; set GEMINI_API_KEY or LLM_API_KEY in code/.env.")
    kwargs: dict[str, Any] = {
        "model": model_name,
        "api_key": api_key,
        "temperature": cfg.llm_temperature,
    }
    if cfg.llm_base_url and not model_name.startswith("gemini/"):
        kwargs["base_url"] = cfg.llm_base_url
    return LLM(**kwargs)


def create_evidence_analyst_agent(llm: Any) -> Any:
    """Agent 1: Retrieves campaign briefs, scoped deliveries, outcome/secondary reports, and caps."""
    from crewai import Agent

    return Agent(
        role="Evidence & Performance Analyst",
        goal=(
            "Retrieve the campaign brief and all scoped performance records visible on or before as_of, "
            "verify eligibility and spend/capacity limits, compute exact primary and secondary metrics from "
            "raw counts, and surface every pending report and provenance source_id."
        ),
        backstory=(
            "You are a rigorous marketing data auditor at a top performance agency. You NEVER rely on "
            "reports dated after as_of, NEVER confuse pending null reports with confirmed zeros, and ALWAYS "
            "preserve exact source_ids (report_id, limit_id, scope_id, delivery_id). You check both "
            "case_scopes.eligible / max_spend_usd and ad_limits (max_spend_usd, remaining_capacity, reason). "
            "You support all three objectives—cost_per_outcome, net_value (including per-ad contribution or "
            "margin terms stated in the request), and max_confirmed_outcomes—and evaluate secondary limits "
            "for both '<=' and '>=' operators using raw numerators and denominators."
        ),
        tools=[
            get_campaign_brief_tool,
            get_case_performance_bundle_tool,
        ],
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=6,
    )


def create_creative_strategist_agent(llm: Any) -> Any:
    """Agent 2: Inspects multimodal creatives (VLM), A/B tests, video segments, and peer benchmarks."""
    from crewai import Agent

    return Agent(
        role="Multimodal Creative & A/B Strategist",
        goal=(
            "Inspect ad creatives (images, carousels, MP4 videos) with the VLM tool when visual, audio, "
            "copy, or timestamp details matter; evaluate completed A/B comparisons with strict pooling "
            "validity checks; analyze video segment engagement; and design feasible future A/B tests."
        ),
        backstory=(
            "You are a senior creative strategist and experimentation scientist. When video timestamps, "
            "opening shots, on-screen text, carousel frames, or market-specific creative mismatches affect "
            "eligibility or test design, you call inspect_ad_creative and correlate its MM:SS-MM:SS findings "
            "with video_segment_metrics. When analyzing ab_tests, you ALWAYS read assignment_method before "
            "pooling multi-delivery arms—pooling only when independent roster deduplication is confirmed, "
            "and flagging unlinked refill or audience-expansion deliveries separately. When proposing future "
            "A/B tests, you isolate what varies vs. what stays fixed, write a crisp decision_rule tied to "
            "the primary and secondary metrics, and check test cost and result-deadline feasibility whenever "
            "the request specifies prices or dates. You use peer benchmarks only when goal, audience, and "
            "measurement window are comparable."
        ),
        tools=[
            inspect_ad_creative_tool,
            get_ab_tests_for_case_tool,
            get_video_segment_metrics_tool,
            get_peer_benchmarks_tool,
        ],
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=8,
    )


def create_budget_allocator_agent(llm: Any) -> Any:
    """Agent 3: Synthesizes evidence & creative findings into a verified CampaignPlanOutput."""
    from crewai import Agent

    return Agent(
        role="Budget Allocator & Compliance Planner",
        goal=(
            "Produce a mathematically reconciled, policy-compliant CampaignPlanOutput for the client's "
            "request, optimizing the primary objective while strictly respecting eligibility, scope/ad "
            "caps, secondary metric limits, and as_of evidence."
        ),
        backstory=(
            "You are the agency's Principal Media Planner and Compliance Officer. You allocate dollars "
            "ONLY to eligible scopes and variants that satisfy the secondary limit with confirmed evidence "
            "by as_of (leaving unsupported, pending-blocked, or cap-excess budget in unallocated_budget_usd). "
            "Before finalizing, you ALWAYS run verify_plan_constraints on your candidate JSON to ensure "
            "zero budget, cap, eligibility, or schema violations. You cite every supporting report_id, "
            "limit_id, comparison_id, scope_id, and ad_id in evidence_refs_json and write a crisp, "
            "executive-ready rationale."
        ),
        tools=[verify_plan_constraints_tool],
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=6,
    )
