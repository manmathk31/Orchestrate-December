# Marketing Campaign Decision Agent & Two-Layer Evaluator

An industry-grade, multi-agent **CrewAI + Gemini Flash** platform built for the HackerRank Orchestrate December 2026 challenge (*Are the Campaigns Working?*). The system recommends budget allocations, multimodal creative edits, and A/B experiment designs across **30 client campaigns** while strictly enforcing `as_of` temporal cutoffs, scope eligibility, spend/capacity caps, and secondary metric limits.

---

## 1. System Architecture

```text
dataset/marketing_requests.csv
       │
       ▼
code/main.py (ThreadPoolExecutor + JSONL Checkpointing + --resume)
       │
       ├──► Pre-Loaded as_of-Safe Context (CampaignDataRepository)
       │      ├── Briefs (30 .md files) & Case Scopes (eligible / caps)
       │      ├── Latest Outcome & Secondary Reports (reported_on <= as_of)
       │      ├── Ad Limits & Conditional Flags (ab_tests / video_segments / media)
       │
       ▼
CrewAI Sequential Multi-Agent Pipeline (code/crew/campaign_crew.py)
  ├── Agent 1: Evidence & Performance Analyst
  │     └── Computes per-(ad, scope) primary & secondary metrics, pending null vs 0
  ├── Agent 2: Multimodal Creative & A/B Strategist
  │     ├── Gemini Flash VLM (JPG, multi-frame carousels, MP4) + Disk Cache
  │     ├── Video Segment Metrics (MM:SS-MM:SS) & Peer Benchmarks
  │     └── A/B Comparison Analysis (assignment_method pooling checks) & Test Design
  └── Agent 3: Budget Allocator & Compliance Planner
        └── Structured Pydantic CampaignPlanOutput + Self-Check & Auto-Repair Gate
       │
       ▼
output.csv (UTF-8, LF, Compact Single-Line JSON)  +  code/traces/<case_id>.json
       │
       ▼
Two-Layer Evaluator (code/evaluation/main.py)
  ├── Layer 1 (audit.py): Schema, Budget, Eligibility, Caps, Secondary Limits, CutoffLeakageIndex
  └── Layer 2 (judge.py): LiteLLM LLM-as-a-Judge (Evidence, Reasoning, Decision)
       │
       ▼
code/evaluation/evaluation.md   &   code/evaluation/usage_report.md
```

---

## 2. Engineering Challenges & How We Solved Them

1. **Multi-Snapshot `as_of` Cutoff Leakage (`code/tools/db_repository.py`):**
   - `outcome_reports` (167 pairs) and `secondary_reports` (76 pairs) contain multiple `reported_on` snapshots per `(delivery_id, event/metric)`. Our repository filters `delivery_date <= as_of` and `reported_on <= as_of`, sorts `ORDER BY reported_on DESC`, and deduplicates to the latest visible snapshot while preserving `settles_on` metadata for `pending` (`null`) reports.
   - `CutoffLeakageIndex` in `code/evaluation/audit.py` independently audits every `source_id` in `evidence_refs_json` across all 6 timestamped SQLite tables.

2. **A/B Test Arm Pooling Integrity (`ab_tests.sqlite`):**
   - 14 A/B arms span multiple `delivery_id`s. Some `assignment_method` records confirm independent roster deduplication (valid to pool), whereas others describe unlinked refill or audience-expansion blocks with repeat shoppers (invalid to pool). `get_ab_tests_for_case` expands every `comparison_id` to all arm deliveries and surfaces `assignment_method` so Agent 2 evaluates pooling validity before combining counts.

3. **Multimodal Carousel & Video Asset Handling (`code/tools/creative_tools.py`):**
   - Six ads in `ads.sqlite` store newline-delimited (`\n`) multi-image carousel paths. Splitting on `\n` resolves all 88 media assets (60 `.jpg` images + 28 `.mp4` videos).
   - `inspect_ad_creative` analyzes single images, multi-frame carousels, and `.mp4` videos (via Gemini Files API upload, `ACTIVE` state polling, and cleanup) and caches results in `code/.runtime/vlm_cache/` under per-key `threading.Lock()` guards.

4. **Historical Spend vs. Forward Cap Disambiguation (`code/crew/campaign_crew.py`):**
   - Initial 37-case sample comparisons against `dataset/sample_output.csv` showed the LLM occasionally confusing historical `delivery_report.spend_usd` or unit `ad_limits.remaining_capacity` with forward USD caps, and conflating a secondary-limit failure in one scope with another scope.
   - We refined the task prompts to enforce strict per-`(ad_id, scope_id)` evaluation, forward-cap maximization `min(case_scopes.max_spend_usd, ad_limits.max_spend_usd)`, exact `arm_id` references, and `$0` allocation omission, backed by a deterministic `verify_plan_against_db` self-repair gate.

5. **Latency, Token Cost & Rate-Limit Optimization:**
   - **Context Pre-Loading & Conditional Tool Gating:** Pre-loading the `as_of`-filtered brief and performance bundle into `evidence_task` and gating empty `ab_tests` / `video_segment_metrics` / `peer` tool hints cut average model calls from **27.1 calls/case** (in the 37-case sample run) down to **15.7 calls/case** (in the scored run), reducing average tokens from **227,839** to **111,912 tokens/case** and cutting cost per case nearly in half (**$0.0243 → $0.0126/case**).
   - **VLM Cache Reuse:** Across the 325 scored cases, the asset-level disk cache achieved **345 cache hits** against **75 live VLM calls** (**82.1% cache hit rate**).
   - **Checkpointing & Multi-Provider Support:** Per-case JSONL checkpointing (`--resume`) and `tenacity` exponential backoff protect long runs from transient `429`/`503` errors, and LiteLLM routing supports Gemini, Groq, xAI/Grok, and OpenAI-compatible endpoints.

---

## 3. Verified Results & Token/Cost Summary

### Sample Benchmark (`dataset/sample_marketing_requests.csv`, 37 Cases)
- **Completion:** 37 / 37 cases (`valid=True`).
- **Two-Layer Evaluator (Layer 1 + Gemini Flash Judge):** **34 PASS | 3 WARN | 0 FAIL** (0 constraint or cutoff failures; 2 WARNs were transient Judge 429s before retry backoff was increased).
- **Usage:** 1,004 model calls | 8,430,056 total tokens | `$0.8990` (`$0.024297`/case).

### Scored Dataset Run (`dataset/marketing_requests.csv`, 325 / 500 Cases Completed)
- **Completion & Scope:** **325 / 500** scored requests completed and exported via `code/main.py --resume --export-only` into `output.csv` (321/325 passed all Layer 1 deterministic checks; 4 cases—`case_77`, `case_126`, `case_212`, `case_317`—had Layer 1 audit violations).
- **Why 175 Cases Remain Unrun:** Execution ran on Google Gemini Free Tier (`gemini-3.5-flash-lite`, capped at **500 requests per day** per API key). Across multiple free-tier keys, each key reached its 500 RPD quota after ~60–95 cases; an experiment with Groq Free Tier (`openai/gpt-oss-120b`) also hit Groq's **8,000 TPM** ceiling. All 325 completed rows and their scored traces (`code/traces/`) are genuine, unedited agent outputs, and `code/evaluation/evaluation.md` honestly records all 500 `case_id`s (321 PASS, 179 FAIL including the 175 unrun cases).
- **Token & Cost Totals (`code/evaluation/usage_report.md`):**
  - **Model:** `gemini-3.5-flash-lite` (Google Gemini)
  - **Total Model Calls:** `5,113`
  - **Input Tokens:** `30,272,423` | **Output Tokens:** `6,099,000` | **Total Tokens:** `36,371,423`
  - **Average Tokens / Request:** `111,912.1`
  - **Estimated Total Cost:** `$4.1001` (`$0.012616` / request)

---

## 4. Setup & Reproduction

```bash
# 1. Create/activate virtual environment and install dependencies
python -m venv venv
venv\Scripts\activate          # Windows (or: source venv/bin/activate on macOS/Linux)
pip install -r code/requirements.txt

# 2. Configure API key (see code/.env.example)
copy code\.env.example code\.env
# Set GEMINI_API_KEY=... (and optional MAX_WORKERS=4 on Tier-1 / paid keys)
```

Run from the repository root:

```bash
# Run offline unit tests (SQLite cutoff isolation, carousel splitting, sample invariants)
python code/tests/test_offline.py

# Generate output.csv for all 500 scored requests (resumable via --resume)
python code/main.py --resume

# Run Two-Layer Evaluator to generate code/evaluation/evaluation.md & usage_report.md
python code/evaluation/main.py
```

### How the Solution Uses Comparisons & Evaluation
- **Comparisons:** `get_ab_tests_for_case` retrieves all deliveries across every arm of a `comparison_id` visible by `as_of`. Agent 2 inspects `assignment_method` before pooling multi-delivery arms and outputs `analyzed` comparisons with exact `arm_id`s, or `proposed` designs with `varied`, `held_fixed`, `decision_rule`, and cost/deadline feasibility.
- **Evaluator:** `code/evaluation/main.py` runs Layer 1 (`audit.py`: CSV/compact JSON validation, schema, budget reconciliation, eligibility, scope/ad caps, pooled secondary limits, and `CutoffLeakageIndex`) followed by Layer 2 (`judge.py`: LLM-as-a-Judge scoring evidence, reasoning, and decision quality).
- **Reproducibility & Nondeterminism:** `LLM_TEMPERATURE=0.1` (and `0.0` for Judge) keeps decisions stable, though minor phrasing variations can occur across LLM runs; all mathematical constraints and `as_of` cutoffs are deterministically verified on every case.
