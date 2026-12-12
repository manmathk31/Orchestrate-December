"""Multimodal Gemini Flash VLM Creative Inspector for images, carousels, and MP4 videos."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

from tenacity import retry, stop_after_attempt, wait_exponential

try:
    from crewai.tools import tool
except ImportError:
    def tool(name: str | None = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            fn.tool_name = name or fn.__name__
            return fn
        return decorator

from config.settings import Settings, get_settings
from tools.retrieval_tools import get_repo


class VLMUsageTracker:
    """Thread-safe accumulator for direct VLM calls, input tokens, and output tokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls: int = 0
        self.cache_hits: int = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0

    def record_live_call(self, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            self.calls += 1
            self.input_tokens += int(input_tokens or 0)
            self.output_tokens += int(output_tokens or 0)

    def record_cache_hit(self) -> None:
        with self._lock:
            self.cache_hits += 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "calls": self.calls,
                "cache_hits": self.cache_hits,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
            }


_VLM_USAGE = VLMUsageTracker()
_KEY_LOCKS_GUARD = threading.Lock()
_KEY_LOCKS: dict[str, threading.Lock] = {}


def get_vlm_usage_tracker() -> VLMUsageTracker:
    """Return global VLM usage tracker for reporting in usage_report.md."""
    return _VLM_USAGE


def _get_key_lock(cache_key: str) -> threading.Lock:
    with _KEY_LOCKS_GUARD:
        if cache_key not in _KEY_LOCKS:
            _KEY_LOCKS[cache_key] = threading.Lock()
        return _KEY_LOCKS[cache_key]


def _cache_key_for_ad(ad_id: str, media_files: list[str]) -> str:
    raw = json.dumps({"ad_id": ad_id, "media_files": media_files}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


_VLM_PROMPT = """You are a senior creative strategist inspecting an advertising creative.
Analyze the attached ad creative (image, multi-frame carousel, or video) along with its copy and CTA.
Return ONLY valid JSON with these exact keys:
{
  "modality": "image | carousel | video | text_only",
  "opening_hook": "What appears in the opening frame or first 00:00-00:03.",
  "scenes_and_timestamps": [
    {"timestamp": "MM:SS-MM:SS or Frame N", "visual_detail": "...", "on_screen_text": "...", "audio_or_vo": "..."}
  ],
  "product_demo_timing": "Exact timestamp range or frame where the product/app/offer is demonstrated, or null.",
  "cta_and_offer_alignment": "How the visual, copy, and CTA align (note any market/language/product mismatch).",
  "creative_strengths": ["..."],
  "creative_risks_or_gaps": ["..."]
}
Be concrete and cite exact MM:SS-MM:SS timestamps for videos or exact Frame numbers for carousels."""


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, min=2, max=20), reraise=True)
def _call_gemini_vlm(
    settings: Settings,
    ad_record: dict[str, Any],
    resolved_paths: list[Path],
) -> tuple[dict[str, Any], int, int]:
    """Invoke Google GenAI Gemini Flash VLM on images, carousels, or MP4 videos."""
    from google import genai
    from google.genai import types

    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set; cannot run live VLM creative inspection.")

    client = genai.Client(api_key=settings.gemini_api_key)
    contents: list[Any] = [
        f"Ad ID: {ad_record.get('ad_id')}\n"
        f"Brand: {ad_record.get('brand')}\n"
        f"CTA: {ad_record.get('cta')}\n"
        f"Ad Copy: {ad_record.get('ad_copy')}\n\n"
        + _VLM_PROMPT
    ]

    uploaded_files: list[Any] = []
    try:
        is_video = any(p.suffix.lower() == ".mp4" for p in resolved_paths)
        if is_video:
            for p in resolved_paths:
                if p.suffix.lower() == ".mp4":
                    uploaded = client.files.upload(file=str(p))
                    deadline = time.time() + 120.0
                    while getattr(uploaded.state, "name", str(uploaded.state)) == "PROCESSING":
                        if time.time() > deadline:
                            raise TimeoutError(f"Timed out waiting for Gemini File processing: {p.name}")
                        time.sleep(2.0)
                        uploaded = client.files.get(name=uploaded.name)
                    if getattr(uploaded.state, "name", str(uploaded.state)) == "FAILED":
                        raise RuntimeError(f"Gemini File processing failed for {p.name}")
                    uploaded_files.append(uploaded)
                    contents.append(uploaded)
        else:
            for idx, p in enumerate(resolved_paths, start=1):
                if len(resolved_paths) > 1:
                    contents.append(f"Carousel Frame {idx} ({p.name}):")
                mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
                contents.append(types.Part.from_bytes(data=p.read_bytes(), mime_type=mime))

        response = client.models.generate_content(
            model=settings.vlm_model,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        raw_text = (response.text or "{}").strip()
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed = {"modality": "video" if is_video else "image", "raw_analysis": raw_text}

        usage = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        return parsed, in_tok, out_tok
    finally:
        for uf in uploaded_files:
            try:
                client.files.delete(name=uf.name)
            except Exception:
                pass


def inspect_ad_creative_impl(ad_id: str, settings: Settings | None = None) -> dict[str, Any]:
    """Core creative inspection implementation with thread-safe disk caching."""
    cfg = settings or get_settings()
    cfg.ensure_runtime_dirs()
    repo = get_repo()
    ads = repo.get_ads_by_ids([ad_id])
    if not ads:
        return {"ad_id": ad_id, "found": False, "error": f"Ad {ad_id} not found in ads.sqlite"}

    ad = ads[0]
    media_files: list[str] = ad.get("media_files", [])
    if not media_files:
        return {
            "ad_id": ad_id,
            "found": True,
            "ad_source": ad.get("ad_source"),
            "brand": ad.get("brand"),
            "cta": ad.get("cta"),
            "ad_copy": ad.get("ad_copy"),
            "media_files": [],
            "analysis": {
                "modality": "text_only",
                "opening_hook": None,
                "scenes_and_timestamps": [],
                "product_demo_timing": None,
                "cta_and_offer_alignment": f"Text-only ad with CTA '{ad.get('cta')}' and copy.",
            },
            "cached": False,
        }

    cache_key = _cache_key_for_ad(ad_id, media_files)
    cache_path = cfg.cache_dir / f"{ad_id}_{cache_key}.json"
    lock = _get_key_lock(cache_key)

    with lock:
        if cache_path.exists():
            _VLM_USAGE.record_cache_hit()
            cached_payload = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_payload["cached"] = True
            return cached_payload

        resolved_paths = [Path(p) for p in ad.get("resolved_media_files", []) if Path(p).exists()]
        if not resolved_paths:
            return {
                "ad_id": ad_id,
                "found": True,
                "media_files": media_files,
                "error": "Media files referenced in ads.sqlite were not found on disk.",
            }

        analysis, in_tok, out_tok = _call_gemini_vlm(cfg, ad, resolved_paths)
        _VLM_USAGE.record_live_call(in_tok, out_tok)

        payload = {
            "ad_id": ad_id,
            "found": True,
            "ad_source": ad.get("ad_source"),
            "brand": ad.get("brand"),
            "cta": ad.get("cta"),
            "ad_copy": ad.get("ad_copy"),
            "media_files": media_files,
            "vlm_model": cfg.vlm_model,
            "analysis": analysis,
            "token_usage": {"input_tokens": in_tok, "output_tokens": out_tok},
            "cached": False,
        }
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload


@tool("inspect_ad_creative")
def inspect_ad_creative_tool(ad_id: str) -> str:
    """Inspect an ad's visual/video creative (JPG image, multi-frame carousel, or MP4 video) plus copy and CTA
    using Gemini Flash VLM. Returns structured scene timestamps (MM:SS-MM:SS), on-screen text, opening hook,
    product demo timing, and CTA/market alignment."""
    return json.dumps(inspect_ad_creative_impl(ad_id), ensure_ascii=False, indent=2)
