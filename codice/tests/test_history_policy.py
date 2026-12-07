"""Ammissione permissiva separata dalla baseline personale della frequenza."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ragequit.common import DAY, UTC, iso
from ragequit.temporal import analyze_temporal, cadence, parameters


def at(year, month=1, day=1):
    return datetime(year, month, day, 12, tzinfo=UTC)


def dataset(dates, until):
    return {
        "schema": 1,
        "meta": {"observed_until": iso(until), "complete_in_declared_scope": True},
        "actors": {"gh:1": {"id": "gh:1", "login": "alice", "identity": "github_user_id"}},
        "commits": [{"sha": str(i), "actor": "gh:1", "at": iso(value)}
                    for i, value in enumerate(dates)],
        "messages": [],
    }


class HistoryPolicyTests(unittest.TestCase):
    def test_default_admits_five_distinct_days_over_three_months_and_ninety_days(self):
        dates = [at(2026, month) for month in range(1, 6)]
        result = cadence(dates, parameters())
        self.assertEqual(parameters()["min_active_days"], 5)
        self.assertTrue(result["eligible"])
        self.assertEqual(result["requirements"],
                         {"min_active_days": 5, "min_span_days": 90, "min_active_months": 3})

    def test_custom_twelve_day_requirement_is_preserved(self):
        dates = [at(2026, month) for month in range(1, 6)]
        params = dict(parameters(), min_active_days=12)
        result = cadence(dates, params)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["requirements"]["min_active_days"], 12)
        self.assertIn("richiesti almeno 12", result["eligible_reason"])

    def test_old_regular_history_survives_a_sparse_recent_tail(self):
        dates = [at(2019, month) for month in range(1, 6)] + [at(2026, 9)]
        result = cadence(dates, parameters())
        self.assertTrue(result["eligible"])
        self.assertEqual(result["history_active_days"], 6)
        self.assertEqual(result["recent_profile"]["active_days"], 1)
        self.assertFalse(result["recent_profile_sufficient"])
        self.assertEqual(result["baseline_source"], "fullhistory")
        self.assertEqual(result["active_days"], 6)

    def test_qualifying_recent_baseline_is_preferred_to_full_history(self):
        recent = [at(2026, month) for month in range(1, 6)]
        result = cadence([at(2019)] + recent, parameters())
        expected = cadence(recent, parameters())
        self.assertTrue(result["eligible"])
        self.assertEqual(result["history_active_days"], 6)
        self.assertEqual(result["active_days"], 5)
        self.assertEqual(result["baseline_source"], "recent365")
        self.assertTrue(result["recent_profile_sufficient"])
        self.assertEqual(result["absence_threshold"], expected["absence_threshold"])
        self.assertEqual(result["baseline_start"], "2026-01-01T00:00:00Z")
        self.assertEqual(result["baseline_end"], "2026-05-01T00:00:00Z")

    def test_fallback_retains_completed_long_pauses_and_returns(self):
        dates = [at(2022, month) for month in range(1, 6)] + [at(2024, 5), at(2025, 5)]
        until = at(2025, 6)
        result = analyze_temporal(dataset(dates, until), parameters())["authors"]["gh:1"]
        cad = result["cadence"]
        self.assertEqual(cad["baseline_source"], "fullhistory")
        self.assertEqual(cad["baseline_gap_samples"], 6)
        long_gap = (dates[5].date() - dates[4].date()).days
        self.assertIn(long_gap, cad["baseline_completed_gaps_days"])
        self.assertIn({"last_before_gap": "2022-05-01", "returned_on": "2024-05-01", "gap_days": long_gap},
                      result["observed_returns_after_long_gap"])
        regular = cadence(dates[:5], parameters())
        self.assertGreater(cad["absence_threshold"], regular["absence_threshold"])

    def test_sparse_multiyear_history_has_a_long_personal_absence_threshold(self):
        dates = [at(year) for year in range(2020, 2025)]
        until = at(2026, 10)
        result = analyze_temporal(dataset(dates, until), parameters())["authors"]["gh:1"]
        cad = result["cadence"]
        self.assertTrue(cad["eligible"])
        self.assertEqual(cad["baseline_source"], "fullhistory")
        self.assertGreaterEqual(cad["absence_threshold"], 1095)
        self.assertLess(result["commit_gap_days"], cad["absence_threshold"])
        self.assertFalse(result["inactive"])

    def test_one_hundred_commits_on_one_day_are_insufficient(self):
        dates = [at(2026, 1)] * 100
        result = analyze_temporal(dataset(dates, at(2026, 10)), parameters())["authors"]["gh:1"]
        cad = result["cadence"]
        self.assertEqual(result["commits"], 100)
        self.assertEqual(cad["history_active_days"], 1)
        self.assertFalse(cad["eligible"])
        self.assertFalse(cad["cadence_supported"])
        self.assertNotIn("absence_threshold", cad)

    def test_ninety_day_span_is_still_required_with_five_days_and_three_months(self):
        dates = [at(2026, 1, 31), at(2026, 2, 1), at(2026, 2, 15), at(2026, 2, 28), at(2026, 3, 1)]
        result = cadence(dates, parameters())
        self.assertEqual(result["history_active_months"], 3)
        self.assertFalse(result["eligible"])
        self.assertIn("giorni di durata", result["eligible_reason"])

    def test_three_active_months_are_still_required(self):
        dates = [at(2026, 1, 1), at(2026, 1, 2), at(2026, 1, 3), at(2026, 5, 1), at(2026, 5, 2)]
        result = cadence(dates, parameters())
        self.assertGreaterEqual(result["history_span_days"], 90)
        self.assertEqual(result["history_active_months"], 2)
        self.assertFalse(result["eligible"])

    def test_current_unfinished_absence_is_never_a_baseline_sample(self):
        dates = [at(2026, month) for month in range(1, 6)]
        near = analyze_temporal(dataset(dates, dates[-1] + DAY), parameters())["authors"]["gh:1"]
        distant = analyze_temporal(dataset(dates, dates[-1] + DAY * 600), parameters())["authors"]["gh:1"]
        self.assertEqual(near["cadence"], distant["cadence"])
        self.assertEqual(distant["cadence"]["baseline_gap_samples"], 4)
        self.assertLess(max(distant["cadence"]["baseline_completed_gaps_days"]), 600)

    def test_future_commits_never_qualify_history_or_change_the_baseline(self):
        until = at(2026, 10)
        dates = [at(2026, month) for month in range(1, 5)]
        before = analyze_temporal(dataset(dates, until), parameters())["authors"]["gh:1"]
        after = analyze_temporal(dataset(dates + [until + DAY * 100], until), parameters())["authors"]["gh:1"]
        self.assertEqual(before, after)
        self.assertFalse(after["cadence"]["eligible"])

    def test_general_admission_does_not_make_seasonal_heuristics_evaluable(self):
        dates = [at(2026, month) for month in range(1, 6)]
        result = analyze_temporal(dataset(dates, at(2026, 6)), parameters())["authors"]["gh:1"]
        self.assertTrue(result["cadence"]["eligible"])
        for name in ("h1", "h2"):
            self.assertFalse(result[name]["available"])
            self.assertIsNone(result[name]["triggered"])

    def test_empty_history_has_explicit_requirements_but_no_inferred_frequency(self):
        result = cadence([], parameters())
        self.assertFalse(result["eligible"])
        self.assertEqual(result["history_active_days"], 0)
        self.assertEqual(result["baseline_gap_samples"], 0)
        self.assertIsNone(result["baseline_start"])
        self.assertIsNone(result["baseline_end"])
        self.assertNotIn("median_gap", result)
        self.assertNotIn("absence_threshold", result)


if __name__ == "__main__":
    unittest.main()
