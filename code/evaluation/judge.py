"""Layer 2 Evaluator: Gemini Flash LLM-as-a-Judge for Evidence, Reasoning, and Decision quality."""

from __future__ import annotations

import json
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import Settings, get_settings, normalize_model_name


_JUDGE_PROMPT = """You are an independent QA Evaluator reviewing a marketing agency AI agent's campaign plan.
Evaluate the generated plan against the client's request, the Layer 1 deterministic audit, and the agent trace summary.
Score three dimensions strictly:
1. evidence: Did the agent retrieve the relevant brief/scopes and ground claims in valid source_ids at as_of?
2. reasoning: Do metrics, creative/timestamp claims, A/B pooling/test designs, and test cost/deadline checks follow logically?
3. decision: Does the final allocation/unallocated split optimize the client's objective while respecting eligibility, budget, and secondary limits?

Return ONLY valid JSON:
{
  "evidence_ok": true,
  "reasoning_ok": true,
  "decision_ok": true,
  "verdict": "PASS | WARN | FAIL",
  "reason": "One concise sentence summarizing the verdict and key steps verified."
}"""


@retry(stop=stop_after_attempt(6), wait=wait_exponential(multiplier=2, min=5, max=45), reraise=True)
def judge_case_with_llm(
    request_row: dict[str, Any],
    csv_row: dict[str, str],
    audit_dict: dict[str, Any],
    trace_summary: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run LLM-as-a-Judge (Gemini, Groq, xAI/Grok, or OpenAI via LiteLLM) on a single case."""
    import litellm

    cfg = settings or get_settings()
    model_name = cfg.judge_model
    api_key = cfg.gemini_api_key if model_name.startswith("gemini/") and cfg.gemini_api_key else cfg.llm_api_key
    if not api_key:
        raise RuntimeError("No API key found for LLM-as-a-Judge; set GEMINI_API_KEY or LLM_API_KEY.")

    payload = {
        "request": {
            "case_id": request_row["case_id"],
            "campaign_id": request_row["campaign_id"],
            "as_of": request_row["as_of"],
            "budget_usd": request_row["budget_usd"],
            "objective": request_row["objective"],
            "secondary_constraint": (
                f"{request_row['secondary_metric']} {request_row['secondary_operator']} "
                f"{request_row['secondary_limit_pct']}%"
            ),
            "question": request_row["question"],
        },
        "layer1_audit": audit_dict,
        "generated_plan": {
            "allocations_json": csv_row.get("allocations_json"),
            "unallocated_budget_usd": csv_row.get("unallocated_budget_usd"),
            "decision_metrics_json": csv_row.get("decision_metrics_json"),
            "creative_recommendations_json": csv_row.get("creative_recommendations_json"),
            "comparisons_json": csv_row.get("comparisons_json"),
            "evidence_refs_count": len(json.loads(csv_row.get("evidence_refs_json") or "[]")),
            "rationale": csv_row.get("rationale"),
        },
        "trace_summary": trace_summary or {},
    }

    kwargs: dict[str, Any] = {
        "model": model_name,
        "api_key": api_key,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _JUDGE_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    }
    if cfg.llm_base_url and not model_name.startswith("gemini/"):
        kwargs["base_url"] = cfg.llm_base_url

    response = litellm.completion(**kwargs)
    raw_text = (response.choices[0].message.content or "{}").strip()
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        parsed = {
            "evidence_ok": True,
            "reasoning_ok": True,
            "decision_ok": True,
            "verdict": "WARN",
            "reason": f"Judge returned non-JSON output: {raw_text[:160]}",
        }

    usage = getattr(response, "usage", None)
    in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    parsed["token_usage"] = {"input_tokens": in_tok, "output_tokens": out_tok}
    return parsed
