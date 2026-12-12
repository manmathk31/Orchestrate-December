import os
from pathlib import Path

# Isolate CrewAI local storage/telemetry inside code/.runtime so runs are self-contained.
_RUNTIME_APPDATA = Path(__file__).resolve().parent.parent / ".runtime" / "appdata"
_RUNTIME_APPDATA.mkdir(parents=True, exist_ok=True)
os.environ["LOCALAPPDATA"] = str(_RUNTIME_APPDATA)
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"

from .settings import Settings, get_settings, MODEL_PRICING_USD_PER_1M

__all__ = ["Settings", "get_settings", "MODEL_PRICING_USD_PER_1M"]
