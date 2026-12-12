"""Thread-safe, as_of-cutoff-enforced SQLite & Campaign Brief Repository."""

from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from config.settings import Settings, get_settings


def _ms_to_timestamp(ms: int) -> str:
    """Format milliseconds into MM:SS string."""
    total_sec = max(0, int(round(ms / 1000.0)))
    mins, secs = divmod(total_sec, 60)
    return f"{mins:02d}:{secs:02d}"


class CampaignDataRepository:
    """Read-only repository over the 8 SQLite databases and 30 campaign briefs."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._brief_index: dict[str, Path] = self._build_brief_index()

    def _build_brief_index(self) -> dict[str, Path]:
        index: dict[str, Path] = {}
        briefs_dir = self.settings.dataset_dir / "campaign_briefs"
        if not briefs_dir.exists():
            return index
        for md_path in sorted(briefs_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            match = re.search(r"\bcampaign_\d+\b", text)
            if match:
                index[match.group(0)] = md_path
        return index

    @contextmanager
    def _connect(self, db_name: str) -> Iterator[sqlite3.Connection]:
        db_path = self.settings.db_paths[db_name]
        if not db_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {db_path}")
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _query(self, db_name: str, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._connect(db_name) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_campaign_brief(self, campaign_id: str) -> dict[str, Any]:
        """Return campaign brief markdown content and filename for campaign_id."""
        md_path = self._brief_index.get(campaign_id)
        if not md_path or not md_path.exists():
            return {"campaign_id": campaign_id, "found": False, "content": ""}
        return {
            "campaign_id": campaign_id,
            "found": True,
            "file_name": md_path.name,
            "content": md_path.read_text(encoding="utf-8"),
        }

    def get_case_scopes(self, case_id: str, include_peer_scopes: bool = False) -> list[dict[str, Any]]:
        """Return all scopes for case_id, optionally including peer scopes (case_id IS NULL)."""
        if include_peer_scopes:
            sql = "SELECT * FROM case_scopes WHERE case_id = ? OR case_id IS NULL ORDER BY scope_id"
            return self._query("case_scopes", sql, (case_id,))
        sql = "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id"
        return self._query("case_scopes", sql, (case_id,))

    def get_ads(self, campaign_id: str, include_peers: bool = True) -> list[dict[str, Any]]:
        """Return campaign (and optionally peer) ads with split carousel media_files."""
        if include_peers:
            sql = "SELECT * FROM ads WHERE campaign_id = ? OR ad_source = 'peer' ORDER BY ad_id"
            rows = self._query("ads", sql, (campaign_id,))
        else:
            sql = "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id"
            rows = self._query("ads", sql, (campaign_id,))

        for row in rows:
            raw_mp = (row.get("media_path") or "").strip()
            rel_paths = [p.strip() for p in raw_mp.splitlines() if p.strip()]
            resolved: list[str] = []
            for rel in rel_paths:
                full = (self.settings.dataset_dir / rel).resolve()
                resolved.append(str(full) if full.exists() else rel)
            row["media_files"] = rel_paths
            row["resolved_media_files"] = resolved
        return rows

    def get_ads_by_ids(self, ad_ids: list[str]) -> list[dict[str, Any]]:
        """Fetch specific ads by ID list."""
        if not ad_ids:
            return []
        placeholders = ",".join("?" for _ in ad_ids)
        rows = self._query("ads", f"SELECT * FROM ads WHERE ad_id IN ({placeholders}) ORDER BY ad_id", tuple(ad_ids))
        for row in rows:
            raw_mp = (row.get("media_path") or "").strip()
            rel_paths = [p.strip() for p in raw_mp.splitlines() if p.strip()]
            row["media_files"] = rel_paths
            row["resolved_media_files"] = [
                str((self.settings.dataset_dir / rel).resolve())
                if (self.settings.dataset_dir / rel).exists()
                else rel
                for rel in rel_paths
            ]
        return rows

    def get_deliveries(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Return deliveries for scope_ids with delivery_date <= as_of."""
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        sql = (
            f"SELECT * FROM delivery_report "
            f"WHERE scope_id IN ({placeholders}) AND delivery_date <= ? "
            f"ORDER BY delivery_date, delivery_id"
        )
        return self._query("delivery_report", sql, (*scope_ids, as_of))

    def get_deliveries_by_ids(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Return deliveries by delivery_ids filtered to delivery_date <= as_of."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        sql = (
            f"SELECT * FROM delivery_report "
            f"WHERE delivery_id IN ({placeholders}) AND delivery_date <= ? "
            f"ORDER BY delivery_date, delivery_id"
        )
        return self._query("delivery_report", sql, (*delivery_ids, as_of))

    def get_latest_outcome_reports(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Return latest outcome/funnel snapshot per (delivery_id, event) with reported_on <= as_of."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        sql = (
            f"SELECT * FROM outcome_reports "
            f"WHERE delivery_id IN ({placeholders}) AND reported_on <= ? "
            f"ORDER BY delivery_id, event, reported_on DESC"
        )
        rows = self._query("outcome_reports", sql, (*delivery_ids, as_of))
        latest: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for r in rows:
            key = (r["delivery_id"], r["event"])
            if key not in seen:
                seen.add(key)
                r["is_pending"] = r["count"] is None
                latest.append(r)
        return latest

    def get_latest_secondary_reports(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Return latest secondary metric snapshot per (delivery_id, metric) with reported_on <= as_of."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        sql = (
            f"SELECT * FROM secondary_reports "
            f"WHERE delivery_id IN ({placeholders}) AND reported_on <= ? "
            f"ORDER BY delivery_id, metric, reported_on DESC"
        )
        rows = self._query("secondary_reports", sql, (*delivery_ids, as_of))
        latest: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for r in rows:
            key = (r["delivery_id"], r["metric"])
            if key not in seen:
                seen.add(key)
                r["is_pending"] = r["numerator"] is None
                latest.append(r)
        return latest

    def get_ad_limits(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Return ad_limits for scope_ids visible by as_of (reported_on <= as_of)."""
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        sql = (
            f"SELECT * FROM ad_limits "
            f"WHERE scope_id IN ({placeholders}) AND reported_on <= ? "
            f"ORDER BY scope_id, ad_id, effective_on DESC, reported_on DESC"
        )
        return self._query("ad_limits", sql, (*scope_ids, as_of))

    def get_ab_tests_for_deliveries(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Return complete A/B comparisons (all arms/deliveries) touching delivery_ids by as_of."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        comp_sql = (
            f"SELECT DISTINCT comparison_id FROM ab_tests "
            f"WHERE delivery_id IN ({placeholders}) AND reported_on <= ?"
        )
        comp_rows = self._query("ab_tests", comp_sql, (*delivery_ids, as_of))
        comp_ids = [r["comparison_id"] for r in comp_rows]
        if not comp_ids:
            return []
        c_placeholders = ",".join("?" for _ in comp_ids)
        full_sql = (
            f"SELECT * FROM ab_tests "
            f"WHERE comparison_id IN ({c_placeholders}) AND reported_on <= ? "
            f"ORDER BY comparison_id, arm_id, delivery_id"
        )
        return self._query("ab_tests", full_sql, (*comp_ids, as_of))

    def get_video_segment_metrics(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Return video segment engagement metrics visible by as_of with formatted timestamps."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        sql = (
            f"SELECT * FROM video_segment_metrics "
            f"WHERE delivery_id IN ({placeholders}) AND reported_on <= ? "
            f"ORDER BY delivery_id, segment_start_ms"
        )
        rows = self._query("video_segment_metrics", sql, (*delivery_ids, as_of))
        for r in rows:
            r["timestamp_range"] = (
                f"{_ms_to_timestamp(r['segment_start_ms'])}–{_ms_to_timestamp(r['segment_end_ms'])}"
            )
        return rows
