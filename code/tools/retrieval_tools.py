"""CrewAI @tool retrieval wrappers over CampaignDataRepository with strict provenance IDs."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Callable

try:
    from crewai.tools import tool
except ImportError:  # Allows offline unit testing before crewai is installed
    def tool(name: str | None = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            fn.tool_name = name or fn.__name__
            return fn
        return decorator

from tools.db_repository import CampaignDataRepository

_REPO: CampaignDataRepository | None = None


def get_repo() -> CampaignDataRepository:
    """Singleton accessor for the read-only CampaignDataRepository."""
    global _REPO
    if _REPO is None:
        _REPO = CampaignDataRepository()
    return _REPO


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


@tool("get_campaign_brief")
def get_campaign_brief_tool(campaign_id: str) -> str:
    """Retrieve the client's campaign brief markdown (goal, qualifying outcome, budget, deadline) for campaign_id."""
    return _json_dumps(get_repo().get_campaign_brief(campaign_id))


def build_case_performance_bundle(
    case_id: str,
    campaign_id: str,
    as_of: str,
    success_event: str,
    secondary_metric: str,
) -> dict[str, Any]:
    """Build the as_of-filtered performance bundle dict for a case_id."""
    repo = get_repo()
    scopes = repo.get_case_scopes(case_id, include_peer_scopes=False)
    scope_ids = [s["scope_id"] for s in scopes]
    ads = repo.get_ads(campaign_id, include_peers=False)
    ad_map = {a["ad_id"]: a for a in ads}

    deliveries = repo.get_deliveries(scope_ids, as_of)
    delivery_ids = [d["delivery_id"] for d in deliveries]

    outcomes = repo.get_latest_outcome_reports(delivery_ids, as_of)
    secondaries = repo.get_latest_secondary_reports(delivery_ids, as_of)
    limits = repo.get_ad_limits(scope_ids, as_of)

    outcomes_by_deliv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in outcomes:
        outcomes_by_deliv[o["delivery_id"]].append(o)

    sec_by_deliv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in secondaries:
        num = s.get("numerator")
        den = s.get("denominator")
        rate_pct = round((num / den) * 100.0, 4) if (num is not None and den and den > 0) else None
        s_enriched = {**s, "rate_pct": rate_pct}
        sec_by_deliv[s["delivery_id"]].append(s_enriched)

    enriched_deliveries: list[dict[str, Any]] = []
    for d in deliveries:
        did = d["delivery_id"]
        ad_info = ad_map.get(d["ad_id"], {})
        enriched_deliveries.append({
            **d,
            "ad_cta": ad_info.get("cta"),
            "ad_copy": ad_info.get("ad_copy"),
            "media_files": ad_info.get("media_files", []),
            "outcome_reports": outcomes_by_deliv.get(did, []),
            "secondary_reports": sec_by_deliv.get(did, []),
        })

    return {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "as_of": as_of,
        "requested_success_event": success_event,
        "requested_secondary_metric": secondary_metric,
        "scopes": scopes,
        "campaign_ads": [
            {
                "ad_id": a["ad_id"],
                "cta": a.get("cta"),
                "ad_copy": a.get("ad_copy"),
                "media_files": a.get("media_files", []),
            }
            for a in ads
        ],
        "ad_limits": limits,
        "deliveries": enriched_deliveries,
    }


@tool("get_case_performance_bundle")
def get_case_performance_bundle_tool(
    case_id: str,
    campaign_id: str,
    as_of: str,
    success_event: str,
    secondary_metric: str,
) -> str:
    """Retrieve all scopes (eligible & ineligible), campaign ads, deliveries, latest outcome/funnel reports,
    latest secondary metric reports, and ad_limits visible on or before as_of for a given case_id."""
    payload = build_case_performance_bundle(
        case_id=case_id,
        campaign_id=campaign_id,
        as_of=as_of,
        success_event=success_event,
        secondary_metric=secondary_metric,
    )
    return _json_dumps(payload)


@tool("get_ab_tests_for_case")
def get_ab_tests_for_case_tool(case_id: str, as_of: str) -> str:
    """Retrieve all completed A/B comparisons touching this case's deliveries on or before as_of,
    including all arm deliveries, assignment_method (for pooling validity), and their outcome/secondary reports."""
    repo = get_repo()
    scopes = repo.get_case_scopes(case_id, include_peer_scopes=False)
    scope_ids = [s["scope_id"] for s in scopes]
    case_deliveries = repo.get_deliveries(scope_ids, as_of)
    case_delivery_ids = [d["delivery_id"] for d in case_deliveries]

    ab_rows = repo.get_ab_tests_for_deliveries(case_delivery_ids, as_of)
    if not ab_rows:
        return _json_dumps({"case_id": case_id, "as_of": as_of, "comparisons": []})

    all_deliv_ids = sorted({r["delivery_id"] for r in ab_rows})
    deliv_map = {d["delivery_id"]: d for d in repo.get_deliveries_by_ids(all_deliv_ids, as_of)}
    outcomes = repo.get_latest_outcome_reports(all_deliv_ids, as_of)
    secondaries = repo.get_latest_secondary_reports(all_deliv_ids, as_of)

    out_by_d: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in outcomes:
        out_by_d[o["delivery_id"]].append(o)

    sec_by_d: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in secondaries:
        num = s.get("numerator")
        den = s.get("denominator")
        rate_pct = round((num / den) * 100.0, 4) if (num is not None and den and den > 0) else None
        sec_by_d[s["delivery_id"]].append({**s, "rate_pct": rate_pct})

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ab_rows:
        did = row["delivery_id"]
        grouped[row["comparison_id"]].append({
            "arm_id": row["arm_id"],
            "delivery_id": did,
            "delivery": deliv_map.get(did),
            "assignment_method": row["assignment_method"],
            "changed_element": row["changed_element"],
            "held_fixed": row["held_fixed"],
            "reported_on": row["reported_on"],
            "outcome_reports": out_by_d.get(did, []),
            "secondary_reports": sec_by_d.get(did, []),
        })

    comparisons = [
        {"comparison_id": cid, "arms_deliveries": items}
        for cid, items in sorted(grouped.items())
    ]
    return _json_dumps({"case_id": case_id, "as_of": as_of, "comparisons": comparisons})


@tool("get_video_segment_metrics")
def get_video_segment_metrics_tool(case_id: str, as_of: str) -> str:
    """Retrieve timestamped video segment engagement metrics (playbacks, CTA clicks, MM:SS bounds)
    for deliveries in case_id visible on or before as_of."""
    repo = get_repo()
    scopes = repo.get_case_scopes(case_id, include_peer_scopes=False)
    scope_ids = [s["scope_id"] for s in scopes]
    deliveries = repo.get_deliveries(scope_ids, as_of)
    delivery_ids = [d["delivery_id"] for d in deliveries]
    deliv_ad = {d["delivery_id"]: d["ad_id"] for d in deliveries}

    segments = repo.get_video_segment_metrics(delivery_ids, as_of)
    for seg in segments:
        seg["ad_id"] = deliv_ad.get(seg["delivery_id"])
    return _json_dumps({"case_id": case_id, "as_of": as_of, "video_segments": segments})


@tool("get_peer_benchmarks")
def get_peer_benchmarks_tool(campaign_id: str, as_of: str) -> str:
    """Retrieve peer/competitor ads (ad_source='peer'), peer scopes, and peer delivery/outcome/secondary
    reports visible on or before as_of for benchmarking and creative inspiration."""
    repo = get_repo()
    all_ads = repo.get_ads(campaign_id, include_peers=True)
    peer_ads = [a for a in all_ads if a.get("ad_source") == "peer"]
    peer_scopes = [s for s in repo.get_case_scopes("__peer__", include_peer_scopes=True) if s["case_id"] is None]
    peer_scope_ids = [s["scope_id"] for s in peer_scopes]
    peer_deliveries = repo.get_deliveries(peer_scope_ids, as_of)
    peer_deliv_ids = [d["delivery_id"] for d in peer_deliveries]

    outcomes = repo.get_latest_outcome_reports(peer_deliv_ids, as_of)
    secondaries = repo.get_latest_secondary_reports(peer_deliv_ids, as_of)

    return _json_dumps({
        "campaign_id": campaign_id,
        "as_of": as_of,
        "peer_ads": [
            {
                "ad_id": a["ad_id"],
                "brand": a.get("brand"),
                "cta": a.get("cta"),
                "ad_copy": a.get("ad_copy"),
                "media_files": a.get("media_files", []),
            }
            for a in peer_ads
        ],
        "peer_scopes": peer_scopes,
        "peer_deliveries": peer_deliveries,
        "peer_outcome_reports": outcomes,
        "peer_secondary_reports": secondaries,
    })
