"""Strict Pydantic v2 schemas for the output.csv contract and CrewAI structured outputs."""

from __future__ import annotations

import json
from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


OUTPUT_CSV_COLUMNS: list[str] = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


def to_compact_json(items: list[BaseModel] | list[dict[str, Any]]) -> str:
    """Serialize a list of Pydantic models or dicts into compact single-line JSON."""
    payload = [
        item.model_dump(mode="json", exclude_none=False) if isinstance(item, BaseModel) else item
        for item in items
    ]
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _clean_dict(d: dict[str, Any], keep_null_keys: set[str] | None = None) -> dict[str, Any]:
    """Strip optional None fields while preserving keys where JSON null is semantically required."""
    keep = keep_null_keys or set()
    return {k: v for k, v in d.items() if v is not None or k in keep}


class ScopeRef(BaseModel):
    """Reference to a delivery scope."""

    model_config = ConfigDict(extra="allow")
    scope_id: str = Field(..., description="Unique scope identifier (e.g., 'scope_110').")


class AllocationItem(BaseModel):
    """A single funded placement allocation."""

    model_config = ConfigDict(extra="allow")
    ad_variant_id: str = Field(..., description="Ad variant ID to fund (e.g., 'ad_12').")
    scope: ScopeRef = Field(..., description="Target eligible scope.")
    allocation_usd: float = Field(..., ge=0.0, description="Allocated budget in USD.")


class PrimaryMetric(BaseModel):
    """Primary optimization metric for an ad and scope."""

    model_config = ConfigDict(extra="allow")
    name: str
    value: Optional[float] = Field(default=None, description="Numeric value, or null when pending/unavailable.")
    unit: str
    status: MetricStatus
    lower_bound: Optional[float] = Field(default=None, description="Optional lower forecast/uncertainty bound.")
    upper_bound: Optional[float] = Field(default=None, description="Optional upper forecast/uncertainty bound.")

    def to_export_dict(self) -> dict[str, Any]:
        return _clean_dict(self.model_dump(mode="json"), keep_null_keys={"value"})


class SecondaryMetric(BaseModel):
    """Secondary constraint metric with operator, limit, and compliance flag."""

    model_config = ConfigDict(extra="allow")
    name: str
    value: Optional[float] = Field(default=None, description="Numeric value, or null when pending/unavailable.")
    unit: str
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: Optional[bool] = Field(
        default=None,
        description="True if passes limit, False if fails, or null if pending/unavailable.",
    )
    numerator: Optional[int] = Field(default=None, description="Underlying numerator count when applicable.")
    denominator: Optional[int] = Field(default=None, description="Underlying denominator count when applicable.")

    def to_export_dict(self) -> dict[str, Any]:
        return _clean_dict(self.model_dump(mode="json"), keep_null_keys={"value", "meets_limit"})


class DecisionMetricItem(BaseModel):
    """Per-ad, per-scope primary and secondary metric record supporting the decision."""

    model_config = ConfigDict(extra="allow")
    ad_variant_id: str
    scope: ScopeRef
    primary: PrimaryMetric
    secondary: SecondaryMetric
    spend_usd: Optional[float] = Field(default=None, description="Observed spend in USD.")
    qualifying_outcomes: Optional[int] = Field(default=None, description="Observed qualifying outcome count.")

    def to_export_dict(self) -> dict[str, Any]:
        data = {
            "ad_variant_id": self.ad_variant_id,
            "scope": self.scope.model_dump(mode="json"),
            "primary": self.primary.to_export_dict(),
            "secondary": self.secondary.to_export_dict(),
        }
        if self.spend_usd is not None:
            data["spend_usd"] = self.spend_usd
        if self.qualifying_outcomes is not None:
            data["qualifying_outcomes"] = self.qualifying_outcomes
        return data


class CreativeRecommendationItem(BaseModel):
    """Creative edit, retention, or new creative brief recommendation."""

    model_config = ConfigDict(extra="allow")
    ad_variant_id: Optional[str] = Field(
        default=None,
        description="Base ad ID, or null for a brand-new creative idea.",
    )
    element: str = Field(..., description="Specific creative element (e.g., 'video opening', 'headline', 'CTA').")
    proposed_change: str = Field(..., description="Concrete creative change or brief.")
    reference: Optional[str] = Field(
        default=None,
        description="Exact timestamp (e.g., '00:03-00:04'), image detail, or copy quote.",
    )
    reason: Optional[str] = Field(default=None, description="Evidence-backed justification.")
    source_id: Optional[str] = Field(default=None, description="Supporting source ID (e.g., 'ad_13', 'video-segment_04').")

    def to_export_dict(self) -> dict[str, Any]:
        return _clean_dict(self.model_dump(mode="json"), keep_null_keys={"ad_variant_id"})


class ComparisonItem(BaseModel):
    """Completed A/B comparison analysis or proposed future A/B test design."""

    model_config = ConfigDict(extra="allow")
    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = Field(
        default=None,
        description="Recorded comparison ID (e.g., 'ab-test_01') when analyzed, or null when proposed.",
    )
    arms: list[str] = Field(default_factory=list, description="Arm IDs or short arm descriptions.")
    varied: list[str] = Field(default_factory=list, description="Elements varied between arms.")
    held_fixed: list[str] = Field(default_factory=list, description="Elements held constant across arms.")
    finding: Optional[str] = Field(default=None, description="Findings for analyzed comparisons.")
    decision_rule: Optional[str] = Field(default=None, description="Decision rule for proposed tests.")
    estimated_cost_usd: Optional[float] = Field(default=None, description="Total test cost (arms + fees) when specified.")
    available_for_test_usd: Optional[float] = Field(default=None, description="Budget remaining after rollout.")
    fits_budget: Optional[bool] = Field(default=None, description="Whether test fits available remaining budget.")
    fits_deadline: Optional[bool] = Field(default=None, description="Whether test settles before requested result deadline.")
    pooled_deliveries: Optional[list[str]] = Field(default=None, description="Delivery IDs pooled when valid.")

    def to_export_dict(self) -> dict[str, Any]:
        return _clean_dict(self.model_dump(mode="json"), keep_null_keys={"comparison_id"})


class EvidenceRefItem(BaseModel):
    """Provenance citation linking a source_id to the claim it supports."""

    model_config = ConfigDict(extra="allow")
    source_id: str = Field(..., description="Exact ID of report, scope, limit, ad, comparison, or brief.")
    detail: str = Field(..., description="Specific fact or metric supported by this source.")


class CampaignPlanOutput(BaseModel):
    """Complete structured output for one marketing request row in output.csv."""

    model_config = ConfigDict(extra="allow")
    case_id: str
    allocations: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float = Field(..., ge=0.0)
    decision_metrics: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_non_negative_allocations(self) -> "CampaignPlanOutput":
        for alloc in self.allocations:
            if alloc.allocation_usd < 0:
                raise ValueError(f"Negative allocation_usd for {alloc.ad_variant_id}")
        return self

    def to_csv_row(self) -> dict[str, str]:
        """Convert to exact output.csv row dictionary with compact single-line JSON cells."""
        unalloc: int | float = (
            int(self.unallocated_budget_usd)
            if float(self.unallocated_budget_usd).is_integer()
            else round(self.unallocated_budget_usd, 2)
        )
        return {
            "case_id": self.case_id,
            "allocations_json": to_compact_json(self.allocations),
            "unallocated_budget_usd": str(unalloc),
            "decision_metrics_json": to_compact_json([m.to_export_dict() for m in self.decision_metrics]),
            "creative_recommendations_json": to_compact_json(
                [c.to_export_dict() for c in self.creative_recommendations]
            ),
            "comparisons_json": to_compact_json([c.to_export_dict() for c in self.comparisons]),
            "evidence_refs_json": to_compact_json(self.evidence_refs),
            "rationale": " ".join(self.rationale.split()),
        }
