"""Centralized configuration, path resolution, and model pricing registry."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from functools import lru_cache

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(dotenv_path: Path, override: bool = False) -> bool:
        if not Path(dotenv_path).exists():
            return False
        for line in Path(dotenv_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if override or k not in os.environ:
                os.environ[k] = v
        return True


# Pricing per 1M tokens (USD) for usage_report.md estimation.
# Keys match normalized model identifiers (with or without 'gemini/' prefix).
MODEL_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.5-flash-lite": {"input": 0.075, "output": 0.30},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
    "gemini-3.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-3.5-flash-lite": {"input": 0.075, "output": 0.30},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "grok-3-mini": {"input": 0.30, "output": 0.50},
    "grok-2": {"input": 2.00, "output": 10.00},
}


def normalize_model_name(model_name: str) -> str:
    """Strip provider prefix such as 'gemini/' for pricing and reporting lookups."""
    if "/" in model_name:
        return model_name.split("/", 1)[1]
    return model_name


def estimate_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a model call given input and output token counts."""
    key = normalize_model_name(model_name)
    rates = MODEL_PRICING_USD_PER_1M.get(key, {"input": 0.15, "output": 0.60})
    return (input_tokens / 1_000_000.0) * rates["input"] + (output_tokens / 1_000_000.0) * rates["output"]


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Marketing Campaign Decision Agent & Evaluator."""

    repo_root: Path
    code_dir: Path
    dataset_dir: Path
    output_csv_path: Path
    cache_dir: Path
    checkpoint_dir: Path
    traces_dir: Path
    evaluation_dir: Path

    gemini_api_key: str
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    vlm_model: str
    judge_model: str
    llm_temperature: float
    max_workers: int
    max_retries: int

    db_paths: dict[str, Path] = field(default_factory=dict)

    def ensure_runtime_dirs(self) -> None:
        """Create runtime cache, checkpoint, trace, and evaluation directories if missing."""
        for d in (self.cache_dir, self.checkpoint_dir, self.traces_dir, self.evaluation_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load environment variables and return immutable Settings instance."""
    code_dir = Path(__file__).resolve().parent.parent
    repo_root = code_dir.parent

    # Load .env from code/ or repo root if present (without overriding explicit env vars)
    for env_candidate in (code_dir / ".env", repo_root / ".env"):
        if env_candidate.exists():
            load_dotenv(env_candidate, override=False)

    dataset_dir = Path(os.getenv("DATASET_DIR", str(repo_root / "dataset"))).resolve()
    output_csv_path = Path(os.getenv("OUTPUT_CSV_PATH", str(repo_root / "output.csv"))).resolve()
    runtime_dir = code_dir / ".runtime"

    db_names = (
        "ab_tests",
        "ad_limits",
        "ads",
        "case_scopes",
        "delivery_report",
        "outcome_reports",
        "secondary_reports",
        "video_segment_metrics",
    )
    db_paths = {name: dataset_dir / f"{name}.sqlite" for name in db_names}

    gemini_key = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", ""))
    llm_key = (
        os.getenv("LLM_API_KEY", "")
        or os.getenv("GROQ_API_KEY", "")
        or os.getenv("XAI_API_KEY", "")
        or os.getenv("OPENAI_API_KEY", "")
        or gemini_key
    )

    settings = Settings(
        repo_root=repo_root,
        code_dir=code_dir,
        dataset_dir=dataset_dir,
        output_csv_path=output_csv_path,
        cache_dir=runtime_dir / "vlm_cache",
        checkpoint_dir=runtime_dir / "checkpoints",
        traces_dir=code_dir / "traces",
        evaluation_dir=code_dir / "evaluation",
        gemini_api_key=gemini_key,
        llm_api_key=llm_key,
        llm_base_url=os.getenv("LLM_BASE_URL", ""),
        llm_model=os.getenv("GEMINI_LLM_MODEL", os.getenv("LLM_MODEL", "gemini/gemini-3.5-flash-lite")),
        vlm_model=os.getenv("GEMINI_VLM_MODEL", "gemini-3.5-flash-lite"),
        judge_model=os.getenv("GEMINI_JUDGE_MODEL", os.getenv("JUDGE_MODEL", "gemini/gemini-3.5-flash-lite")),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
        max_workers=int(os.getenv("MAX_WORKERS", "4")),
        max_retries=int(os.getenv("MAX_RETRIES", "4")),
        db_paths=db_paths,
    )
    return settings
