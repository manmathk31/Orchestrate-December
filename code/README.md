# Marketing Campaign Decision Agent & Evaluator

A multi-agent **CrewAI + Gemini Flash** platform for budget allocation, multimodal creative inspection, A/B experiment analysis, and automated two-layer evaluation across 30 client campaigns and 500 scored requests.

---

## Architecture Overview

```text
marketing_requests.csv ──► ThreadPool Runner + JSONL Checkpointing (code/main.py)
                                 │
                                 ▼
                    CrewAI Sequential Pipeline (code/crew/campaign_crew.py)
                      ├── 1. Evidence & Performance Analyst
                      │      └── Briefs, Scopes, Ad Limits, Latest Outcomes/Secondaries (as_of-safe)
                      ├── 2. Multimodal Creative & A/B Strategist
                      │      └── Gemini Flash VLM (JPG, Carousel, MP4) + Disk Cache, A/B Pooling, Video Segments
                      └── 3. Budget Allocator & Compliance Planner
                             └── Pydantic CampaignPlanOutput + Self-Check & Auto-Repair Gate
                                 │
                                 ▼
                    output.csv (UTF-8, LF, Compact JSON) + code/traces/<case_id>.json
                                 │
                                 ▼
                    Two-Layer Evaluator (code/evaluation/main.py)
                      ├── Layer 1: Schema, Budget, Eligibility, Caps, Secondary Limits, Cutoff Leakage
                      └── Layer 2: Gemini Flash LLM-as-a-Judge (Evidence, Reasoning, Decision)
                                 │
                                 ▼
                    evaluation/evaluation.md  &  evaluation/usage_report.md
```

### Key Design Decisions
1. **Strict `as_of` Temporal Isolation:** `CampaignDataRepository` (`code/tools/db_repository.py`) enforces `delivery_date <= as_of` and `reported_on <= as_of` across all 8 SQLite databases, deduplicating multi-snapshot `(delivery_id, event/metric)` rows by latest `reported_on DESC` and preserving `settles_on` metadata for pending (`null`) reports.
2. **A/B Pooling Integrity:** `get_ab_tests_for_case` expands every `comparison_id` to all arm deliveries and surfaces `assignment_method` so the Creative & A/B Strategist only pools multi-delivery arms when independent roster deduplication is verified.
3. **Multimodal VLM Inspection with Disk Caching:** `inspect_ad_creative` (`code/tools/creative_tools.py`) inspects single `.jpg` images, multi-frame `.jpg` carousels, and `.mp4` videos via Gemini Flash, caching results in `code/.runtime/vlm_cache/` with thread-safe per-asset locking to avoid redundant uploads across 500 cases.
4. **Self-Verifying Allocation & Auto-Repair:** Agent 3 validates every candidate plan with `verify_plan_constraints` before finalizing; `run_campaign_case` runs a deterministic verification gate and triggers a targeted repair pass if any constraint violation is detected.
5. **Two-Layer Evaluation:** `code/evaluation/main.py` combines deterministic constraint + `CutoffLeakageIndex` auditing (`audit.py`) with an independent Gemini Flash LLM-as-a-Judge (`judge.py`).

---

## Setup

```bash
# 1. Activate the virtual environment
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

# 2. Install dependencies
pip install -r code/requirements.txt

# 3. Configure environment
copy code\.env.example code\.env
# Edit code\.env and set GEMINI_API_KEY=...
```

---

## Reproducing `output.csv` and Evaluation Reports

Run from the repository root:

```bash
# Generate output.csv for all 500 scored requests (supports --resume on interruption)
python code/main.py

# Run the Two-Layer Evaluator to generate evaluation/evaluation.md and evaluation/usage_report.md
python code/evaluation/main.py
```

Optional sample & targeted flags:
- `python code/main.py --sample` — run the 37 sample requests (`dataset/sample_marketing_requests.csv`).
- `python code/main.py --cases case_01,case_13 --sample` — run specific cases.
- `python code/main.py --resume` — resume from `code/.runtime/checkpoints/`.
- `python code/tests/test_offline.py` — run offline repository & invariant unit tests.

---

## Model Costs & Nondeterminism
- **Models:** Uses `gemini/gemini-3.5-flash-lite` (CrewAI agents & LLM-as-a-Judge) and `gemini-3.5-flash-lite` (VLM creative inspector), configurable via `code/.env`.
- **Nondeterminism:** Even at `LLM_TEMPERATURE=0.1` (and `0.0` for VLM/Judge), LLM phrasing and creative/test wording can vary slightly across runs. Mathematical constraints (budget reconciliation, eligibility, scope/ad caps, secondary limits, and `as_of` cutoff) are deterministically enforced and verified on every case.
- **Usage & Cost:** Exact call counts, input/output tokens, per-request averages, and estimated USD costs for the scored run are reported in `evaluation/usage_report.md`.
