# Marketing Campaign Decision Agent & Two-Layer Evaluator

An end-to-end, multi-agent **CrewAI + Gemini Flash** decision platform built for the HackerRank Orchestrate December 2026 challenge (*Are the Campaigns Working?*). Given a client campaign brief, historical delivery/funnel/outcome/secondary SQLite databases, A/B test logs, video segment engagement metrics, and multimodal ad creatives (`.jpg` images, multi-frame carousels, and `.mp4` videos), the system determines where to allocate each client's remaining budget, what creative edits or A/B tests to run next, and how much unsupported budget to hold unallocated.

---

## 1. Problem Scope & Dataset Profile

- **Scored Workload:** `500` marketing requests (`dataset/marketing_requests.csv`) across `30` client campaigns (`dataset/campaign_briefs/*.md`).
  - **Primary Objectives:** `cost_per_outcome` (418 cases), `net_value` (52 cases, including 36 with `outcome_value_usd`, 10 with `incentive_cost_usd`, and 94 with natural-language contribution/margin terms), and `max_confirmed_outcomes` (30 cases).
  - **Secondary Constraints:** `33` unique secondary metrics (`<=` in 490 cases, `>=` in 10 cases).
- **Relational & Multimodal Store (`dataset/`):**
  - `8` SQLite databases: `case_scopes.sqlite` (1,239 rows: 726 eligible, 468 ineligible, 45 peer), `ad_limits.sqlite` (792 rows), `ads.sqlite` (221 ads: 207 campaign, 14 peer), `delivery_report.sqlite` (2,155 rows), `outcome_reports.sqlite` (4,571 rows), `secondary_reports.sqlite` (2,193 rows), `ab_tests.sqlite` (210 rows across 98 comparisons), and `video_segment_metrics.sqlite` (594 rows).
  - `88` media files (`60` `.jpg` images + `28` `.mp4` videos), including `6` multi-frame carousel ads stored as newline-delimited (`\n`) paths.
- **Validation Benchmark:** `37` worked plans (`dataset/sample_marketing_requests.csv` / `dataset/sample_output.csv`) covering all 3 objectives, both `<=` and `>=` operators, pending secondary reports, A/B test feasibility, and a `$0` budget edge case (`case_34`).

---

## 2. Repository & Module Structure

```text
code/
├── main.py                      # Concurrent CLI runner (--sample, --cases, --limit, --workers, --resume, --export-only)
├── requirements.txt             # Pinned dependencies (crewai, google-genai, litellm, pydantic, python-dotenv, tenacity)
├── .env.example                 # Configuration template for API keys, model routing, concurrency, and retries
├── README.md                    # Solution architecture, engineering decisions, metrics, and reproduction guide
├── config/
│   ├── __init__.py              # Runtime LOCALAPPDATA isolation & telemetry suppression for CrewAI
│   └── settings.py              # Immutable Settings dataclass, DB path registry, pricing table, cost estimator
├── schemas/
│   └── models.py                # Strict Pydantic v2 output.csv contract & compact single-line JSON serializer
├── tools/
│   ├── db_repository.py         # Thread-safe read-only SQLite repository with as_of cutoff & snapshot deduplication
│   ├── retrieval_tools.py       # CrewAI @tool wrappers + pre-loaded performance bundle builder with source_ids
│   ├── creative_tools.py        # Gemini Flash VLM creative inspector (JPG, carousel, MP4) + disk cache + usage tracker
│   └── verification_tools.py    # 5-point deterministic constraint & math verifier (agent self-check + Layer 1 audit)
├── agents/
│   └── marketing_agents.py      # Agent 1 (Evidence Analyst), Agent 2 (Creative/A/B Strategist), Agent 3 (Budget Allocator)
├── crew/
│   └── campaign_crew.py         # 3-task sequential CrewAI pipeline, context pre-loading, self-repair gate, trace writer
├── evaluation/
│   ├── audit.py                 # Layer 1 Evaluator: CSV/JSON format, constraints, and CutoffLeakageIndex
│   ├── judge.py                 # Layer 2 Evaluator: LiteLLM LLM-as-a-Judge (evidence, reasoning, decision)
│   ├── main.py                  # Evaluator CLI generating evaluation.md and usage_report.md
│   ├── evaluation.md            # Per-case verdicts for all 500 scored requests
│   └── usage_report.md          # Model call, token, average, and cost breakdown for the scored run
├── tests/
│   └── test_offline.py          # Offline unit tests for brief loading, as_of filtering, carousels, and gold invariants
└── traces/                      # Saved per-case execution traces (<case_id>.json) for the 325 completed cases
```

---

## 3. Multi-Agent Architecture & Execution Flow

1. **Context Pre-Loading (`code/crew/campaign_crew.py` & `code/tools/retrieval_tools.py`):**
   - Before invoking the Crew for a `case_id`, `run_campaign_case()` retrieves the `as_of`-filtered campaign brief and `build_case_performance_bundle()` (scopes, campaign ads, `ad_limits`, deliveries, and latest outcome/secondary snapshots) and checks whether `ab_tests`, `video_segment_metrics`, media assets, or peer-benchmark keywords apply.
   - Injecting this `as_of`-filtered context directly into Agent 1 eliminates 4–6 redundant retrieval round-trips per case while preserving all `@tool` hooks for deeper inspection.

2. **Agent 1 — Evidence & Performance Analyst (`code/agents/marketing_agents.py`):**
   - Evaluates every `(ad_id, scope_id)` pair strictly within its own `scope_id` (preventing a failure in one market from disqualifying the same ad in a passing market).
   - Separates `confirmed` outcomes/rates from `pending` (`count IS NULL` / `numerator IS NULL` → JSON `null` with `settles_on` dates) and `confirmed zero` (`0`).
   - Parses question-embedded contribution terms, margins, test fees, and deadlines alongside CSV columns.

3. **Agent 2 — Multimodal Creative & A/B Strategist (`code/agents/marketing_agents.py`):**
   - Bound to `inspect_ad_creative`, `get_ab_tests_for_case`, `get_video_segment_metrics`, and `get_peer_benchmarks`.
   - Calls `inspect_ad_creative` (Gemini Flash VLM) on `.jpg` images, multi-frame `.jpg` carousels, and `.mp4` videos (uploaded via Gemini Files API, polled until `ACTIVE`, and cleaned up in `finally`), extracting `MM:SS–MM:SS` scene timestamps, opening hooks, product demo timing, on-screen text, and copy/CTA alignment.
   - Reads `ab_tests.assignment_method` before pooling multi-delivery arms—pooling only when independent roster deduplication is verified, and keeping unlinked refill/audience-expansion blocks separate.
   - Designs proposed future A/B tests with isolated `varied` vs. `held_fixed` lists, a quantitative `decision_rule`, and `estimated_cost_usd` / `available_for_test_usd` / `fits_budget` / `fits_deadline` checks when prices or dates are specified.

4. **Agent 3 — Budget Allocator & Compliance Planner (`code/agents/marketing_agents.py`):**
   - Synthesizes Agent 1 and Agent 2 outputs into `CampaignPlanOutput` (`output_pydantic`), maximizing allocation up to `min(case_scopes.max_spend_usd, ad_limits.max_spend_usd)` for compliant eligible pairs, omitting `$0` entries from `allocations_json`, and holding unsupported/cap-excess spend in `unallocated_budget_usd`.
   - Runs `verify_plan_constraints` to self-check before returning.

5. **Deterministic Gate & Self-Repair Loop (`code/crew/campaign_crew.py`):**
   - `run_campaign_case()` runs `verify_plan_against_db()` on Agent 3's output. If any schema, budget reconciliation, eligibility, cap, secondary-limit, or pending-`null` violation is found, a targeted `repair_task` re-invokes Agent 3 with the exact violation list.
   - Captures CrewAI `token_usage` + `VLMUsageTracker` deltas and writes the full trace (`task_outputs`, `audit`, `usage`, `final_plan`) to `code/traces/<case_id>.json`.

---

## 4. Engineering Challenges & How We Solved Them

| Challenge Discovered | Root Cause | Solution Implemented |
| --- | --- | --- |
| **Multi-snapshot cutoff leakage** | `outcome_reports` (167 pairs) and `secondary_reports` (76 pairs) store multiple `reported_on` rows per `(delivery_id, event/metric)`. | `CampaignDataRepository` filters `reported_on <= as_of`, sorts `ORDER BY reported_on DESC`, and deduplicates to the latest snapshot; `CutoffLeakageIndex` audits all cited `source_id`s across 6 SQLite tables. |
| **Carousel media paths** | 6 ads in `ads.sqlite` store newline-separated (`\n`) image lists (e.g., `ad_36` has 8 frames). | `get_ads()` and `get_ads_by_ids()` split `media_path` on `\n`, resolve all frames under `dataset/`, and pass them sequentially to the VLM. |
| **Historical spend vs. forward cap confusion** | Early sample runs occasionally used `delivery_report.spend_usd` or unit `ad_limits.remaining_capacity` as the USD allocation cap, or emitted `$0.0` allocations. | Added explicit forward-cap rules (`min(case_scopes.max_spend_usd, ad_limits.max_spend_usd)`), per-scope isolation, and `$0` omission to `allocation_task`. |
| **CrewAI storage permission error** | CrewAI attempts to read/write credentials under `%LOCALAPPDATA%\crewai` on import. | `code/config/__init__.py` redirects `LOCALAPPDATA` to `code/.runtime/appdata` and disables CrewAI/OTEL telemetry prior to importing `crewai`. |
| **High call count & VLM latency** | Unoptimized runs averaged `27.1` model calls/case (`$0.0243`/case) and re-inspected shared media assets. | Context pre-loading + conditional tool gating reduced calls to `15.7`/case (`$0.0126`/case); thread-safe VLM disk caching (`code/.runtime/vlm_cache/`) achieved **345 cache hits** vs. **75 live VLM calls** (**82.1% hit rate**). |
| **Rate-limit & interruption resilience** | Free-tier 15 RPM / 500 RPD limits and transient `503` spikes can interrupt 500-case runs. | Added `tenacity` exponential backoff, thread-safe JSONL checkpointing (`--resume`), and LiteLLM multi-provider routing (Gemini, Groq, xAI/Grok, OpenAI). |

---

## 5. Two-Layer Evaluator & Verified Results

### Evaluator Design (`code/evaluation/`)
- **Layer 1 (`audit.py`):** Validates CSV/compact single-line JSON formatting, `CampaignPlanOutput` schema, `sum(allocation_usd) + unallocated_budget_usd == budget_usd`, `case_scopes.eligible == 1` & `max_spend_usd`, `ad_limits` visible at `as_of`, pooled `secondary_reports` limit compliance (`<=` and `>=`), pending `null` consistency, `fits_budget` consistency, non-empty `evidence_refs_json`, and zero `as_of` cutoff leakage via `CutoffLeakageIndex`.
- **Layer 2 (`judge.py`):** Independent LLM-as-a-Judge scoring `evidence_ok`, `reasoning_ok`, and `decision_ok` against the request, Layer 1 audit, and agent trace summary.

### Verified Run Metrics
1. **37-Case Sample Benchmark (`dataset/sample_marketing_requests.csv`):**
   - **Completion:** `37 / 37` cases (`valid=True`).
   - **Two-Layer Evaluator (Layer 1 + Gemini Flash Judge):** **34 PASS | 3 WARN | 0 FAIL** (0 constraint or cutoff violations; 2 WARNs were transient Judge 429s before Judge retry backoff was increased to 6 attempts).
   - **Layer 1 Audit on Gold `dataset/sample_output.csv`:** **0 FAIL** across all 37 gold plans.
   - **Sample Usage:** `1,004` calls | `8,430,056` tokens (`227,839.4`/case) | `$0.8990` (`$0.024297`/case).

2. **500-Case Scored Dataset (`dataset/marketing_requests.csv` → `output.csv`):**
   - **Completed & Exported:** **325 / 500** scored cases generated via `code/main.py --resume --export-only` (`output.csv`: 325 data rows, exact header, UTF-8, LF line endings, compact single-line JSON).
   - **Layer 1 Audit (`code/evaluation/evaluation.md`):** **321 PASS | 0 WARN | 179 FAIL** (`321 / 325` completed cases passed every deterministic constraint and cutoff check; `4` completed cases—`case_77`, `case_126`, `case_212`, `case_317`—had Layer 1 violations; `175` cases were not run).
   - **Quota Constraint Explanation:** Execution ran on Google Gemini Free Tier (`gemini-3.5-flash-lite`, **500 RPD** cap per API key). Across the available free-tier keys, each key exhausted its 500 RPD quota after ~60–95 cases; an experiment on Groq Free Tier (`openai/gpt-oss-120b`) also hit Groq's **8,000 TPM** limit. No rows were fabricated or hand-edited.
   - **Token & Cost Totals (`code/evaluation/usage_report.md`):**
     - **Model:** `gemini-3.5-flash-lite` (Google Gemini)
     - **Total Model Calls:** `5,113` (`15.7` avg/case)
     - **Input Tokens:** `30,272,423` | **Output Tokens:** `6,099,000` | **Total Tokens:** `36,371,423` (`111,912.1` avg/case)
     - **Estimated Total Cost:** `$4.1001` (`$0.012616` / request)

---

## 6. Setup & Reproduction

```bash
# 1. Activate virtual environment and install dependencies
venv\Scripts\activate          # Windows (or: source venv/bin/activate on macOS/Linux)
pip install -r code/requirements.txt

# 2. Configure API key (see code/.env.example)
copy code\.env.example code\.env
# Set GEMINI_API_KEY=... (set MAX_WORKERS=1 for free-tier 15 RPM, or 4-6 on Tier 1)
```

Run from the repository root:

```bash
# Offline unit tests (DB repository, cutoff isolation, carousel splitting, sample invariants)
python code/tests/test_offline.py -v

# Run all 500 scored requests (resumable with --resume; export checkpoints with --export-only)
python code/main.py --resume

# Run Two-Layer Evaluator to generate code/evaluation/evaluation.md & usage_report.md
python code/evaluation/main.py
```

### Reproducibility & Nondeterminism
`LLM_TEMPERATURE=0.1` (and `0.0` for VLM/Judge) minimizes variance, though minor wording differences in `rationale`, `creative_recommendations_json`, and `comparisons_json` can occur across runs. All schema, budget reconciliation, eligibility, cap, secondary-limit, and `as_of` cutoff invariants are deterministically enforced and audited on every case.
