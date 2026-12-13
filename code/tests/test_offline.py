"""Offline verification suite for DB repository, cutoff isolation, and sample_output.csv auditing."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


class TestOfflineDataAndCutoff(unittest.TestCase):
    """Tests that run purely on stdlib + SQLite without requiring live API keys."""

    def test_briefs_and_scopes_load(self) -> None:
        from tools.db_repository import CampaignDataRepository
        from config.settings import Settings

        repo_root = CODE_DIR.parent
        dataset_dir = repo_root / "dataset"
        db_names = (
            "ab_tests", "ad_limits", "ads", "case_scopes",
            "delivery_report", "outcome_reports", "secondary_reports", "video_segment_metrics",
        )
        settings = Settings(
            repo_root=repo_root,
            code_dir=CODE_DIR,
            dataset_dir=dataset_dir,
            output_csv_path=repo_root / "output.csv",
            cache_dir=CODE_DIR / ".runtime" / "vlm_cache",
            checkpoint_dir=CODE_DIR / ".runtime" / "checkpoints",
            traces_dir=CODE_DIR / "traces",
            evaluation_dir=CODE_DIR / "evaluation",
            gemini_api_key="",
            llm_api_key="",
            llm_base_url="",
            llm_model="gemini/gemini-3.5-flash-lite",
            vlm_model="gemini-3.5-flash-lite",
            judge_model="gemini/gemini-3.5-flash-lite",
            llm_temperature=0.1,
            max_workers=4,
            max_retries=4,
            db_paths={n: dataset_dir / f"{n}.sqlite" for n in db_names},
        )
        repo = CampaignDataRepository(settings=settings)
        brief = repo.get_campaign_brief("campaign_03")
        self.assertTrue(brief["found"])
        self.assertIn("Starbucks", brief["content"])

        scopes = repo.get_case_scopes("case_01")
        self.assertGreater(len(scopes), 0)
        scope_ids = [s["scope_id"] for s in scopes]

        deliveries = repo.get_deliveries(scope_ids, "2026-06-05")
        self.assertTrue(all(d["delivery_date"] <= "2026-06-05" for d in deliveries))

        deliv_ids = [d["delivery_id"] for d in deliveries]
        outcomes = repo.get_latest_outcome_reports(deliv_ids, "2026-06-05")
        self.assertTrue(all(o["reported_on"] <= "2026-06-05" for o in outcomes))

        secs = repo.get_latest_secondary_reports(deliv_ids, "2026-06-05")
        self.assertTrue(all(s["reported_on"] <= "2026-06-05" for s in secs))

        # Carousel media splitting test
        ads = repo.get_ads_by_ids(["ad_36"])
        self.assertEqual(len(ads[0]["media_files"]), 8)
        self.assertTrue(all(Path(p).exists() for p in ads[0]["resolved_media_files"]))

    def test_sample_output_json_and_budget_invariants(self) -> None:
        repo_root = CODE_DIR.parent
        with (repo_root / "dataset" / "sample_marketing_requests.csv").open("r", encoding="utf-8") as f:
            reqs = {r["case_id"]: r for r in csv.DictReader(f)}
        with (repo_root / "dataset" / "sample_output.csv").open("r", encoding="utf-8") as f:
            outs = list(csv.DictReader(f))

        self.assertEqual(len(outs), 37)
        for row in outs:
            cid = row["case_id"]
            budget = float(reqs[cid]["budget_usd"])
            unalloc = float(row["unallocated_budget_usd"])
            allocs = json.loads(row["allocations_json"])
            self.assertAlmostEqual(sum(a["allocation_usd"] for a in allocs) + unalloc, budget, places=2)
            for col in (
                "allocations_json",
                "decision_metrics_json",
                "creative_recommendations_json",
                "comparisons_json",
                "evidence_refs_json",
            ):
                parsed = json.loads(row[col])
                self.assertIsInstance(parsed, list)


if __name__ == "__main__":
    unittest.main(verbosity=2)
