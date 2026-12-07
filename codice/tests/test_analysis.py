"""Controlli di correttezza temporale e trattamento dei testi non valutabili."""
from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ragequit.common import DAY, UTC, dt, iso
from ragequit.temporal import analyze_temporal, dataset_sha256, parameters, seasonal_h1, seasonal_h2, validate_parameters
from ragequit.sentiment import Sentiment, prepare_messages


def at(year, month, day=1, hour=12):
    return datetime(year, month, day, hour, tzinfo=UTC)


def data_for(dates, until):
    return {"schema": 1, "meta": {"observed_until": iso(until), "complete_in_declared_scope": True},
            "actors": {"gh:1": {"id": "gh:1", "login": "alice", "identity": "github_user_id"}},
            "commits": [{"sha": str(i), "actor": "gh:1", "at": iso(value)} for i, value in enumerate(dates)],
            "messages": []}


class TemporalTests(unittest.TestCase):
    def test_unknown_or_invalid_parameters_rejected(self):
        for invalid in ({"history_dayz": 3}, {"history_days": True}, {"gap_multiplier": float("nan")},
                        {"min_text_coverage": 1.1}, {"min_active_days": 1.5}, {"season_min_years": 1}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_parameters(invalid)
        self.assertEqual(validate_parameters({"social_parameter": 7}, allow_extra=True)["social_parameter"], 7)

    def test_only_complete_prior_seasons_support_h1(self):
        dates = [at(2025, 1) + DAY * i * 7 for i in range(40)]
        result = seasonal_h1(dates, at(2025, 12), parameters())
        self.assertFalse(result["available"])
        self.assertIsNone(result["triggered"])

    def test_h1_does_not_learn_current_unfinished_pause(self):
        dates = [at(2022, 1) + DAY * i * 7 for i in range(190)]
        until = at(2026, 10)
        result = seasonal_h1(dates, until, parameters())
        self.assertTrue(result["available"])
        self.assertTrue(result["triggered"])
        self.assertEqual(result["metrics"]["historical_max_gap_days"], 7)
        self.assertEqual(result["metrics"]["absence_threshold_days"], 7)

    def test_h2_detects_drop_when_seasonality_is_flat(self):
        dates = [at(year, month, day) for year in range(2022, 2027) for month in range(1, 13)
                 for day in (2, 7, 12, 17, 22, 27) if (year, month) <= (2026, 8)]
        result = seasonal_h2(dates, at(2026, 10, 1, 0), parameters())
        self.assertTrue(result["available"])
        self.assertTrue(result["triggered"])
        self.assertEqual(result["metrics"]["recent_commits"], 0)
        self.assertEqual(result["metrics"]["seasonally_adjusted_drop_fraction"], 1)

    def test_h2_rejects_drop_explained_by_historical_seasons(self):
        dates = []
        for year in range(2022, 2027):
            for month in range(1, 13):
                if (year, month) > (2026, 9):
                    continue
                days = range(1, 31) if month == 8 else (2, 7, 12, 17, 22, 27)
                dates.extend(at(year, month, day) for day in days)
        result = seasonal_h2(dates, at(2026, 10, 1, 0), parameters())
        self.assertTrue(result["available"])
        self.assertGreater(result["metrics"]["raw_drop_fraction"], .5)
        self.assertFalse(result["triggered"])

    def test_future_activity_never_changes_features(self):
        until = at(2026, 10)
        data = data_for([until - DAY * (180 + i * 7) for i in range(30)], until)
        before = analyze_temporal(data, parameters())
        data["commits"].append({"actor": "gh:1", "sha": "future", "at": iso(until + DAY)})
        data["messages"].append({"actor": "gh:1", "id": "future", "at": iso(until + DAY), "text": "hello"})
        after = analyze_temporal(data, parameters())
        self.assertEqual(before["authors"], after["authors"])
        self.assertNotEqual(before["dataset_sha256"], after["dataset_sha256"])

    def test_empty_review_is_activity_and_prevents_abandonment(self):
        until = at(2026, 10)
        data = data_for([until - DAY * (180 + i * 7) for i in range(30)], until)
        data["messages"].append({"actor": "gh:1", "id": "review:1", "at": iso(until - DAY),
                                 "text": "", "kind": "review"})
        actor = analyze_temporal(data, parameters())["authors"]["gh:1"]
        self.assertFalse(actor["inactive"])
        self.assertTrue(actor["other_activity"])
        self.assertEqual(actor["all_activity_gap_days"], 1)

    def test_fingerprint_is_order_independent_and_inputs_are_untouched(self):
        until = at(2026, 10)
        data = data_for([until - DAY * 2], until)
        backup = copy.deepcopy(data)
        result = analyze_temporal(data, parameters())
        reordered = dict(reversed(list(data.items())))
        self.assertEqual(dataset_sha256(data), dataset_sha256(reordered))
        self.assertEqual(result["dataset_sha256"], dataset_sha256(data))
        self.assertEqual(data, backup)

    def test_identity_coverage_covers_all_observed_commits(self):
        until = at(2026, 10)
        data = data_for([until - DAY * 2], until)
        data["actors"]["mail:2"] = {"id": "mail:2", "identity": "git_email"}
        data["commits"].append({"actor": "mail:2", "sha": "unresolved", "at": iso(until - DAY)})
        result = analyze_temporal(data, parameters())
        self.assertEqual(result["identity_coverage"], .5)
        self.assertEqual(result["authors"]["gh:1"]["identity_coverage"], .5)


class SentimentTests(unittest.TestCase):
    def test_short_and_training_overlap_texts_are_unknown_not_neutral(self):
        scorer = Sentiment.__new__(Sentiment)
        scorer.known_training = {"this exact sentence is a training example"}
        for text, status in (("ok", "too_short"), ("This exact sentence is a training example", "training_overlap")):
            result = scorer.score(text)
            self.assertEqual(result["sentiment_status"], status)
            self.assertNotIn("p_negative", result)
            self.assertNotIn("label", result)

    def test_post_cutoff_edits_and_unknown_review_versions_are_not_scored(self):
        until = at(2026, 10)
        data = data_for([], until)
        data["meta"]["collected_at"] = iso(until + DAY * 5)
        data["messages"] = [
            {"actor": "gh:1", "id": "edited", "at": iso(until - DAY), "updated_at": iso(until + DAY), "text": "I am so angry at this"},
            {"actor": "gh:1", "id": "review", "at": iso(until - DAY), "kind": "review", "text": "I am so angry at this"},
            {"actor": "gh:1", "id": "future", "at": iso(until + DAY), "text": "I am so angry at this"},
        ]
        class NoScoring:
            def score(self, _):
                raise AssertionError("Un testo non osservabile non deve entrare nel modello")
        scored = prepare_messages(data, until, NoScoring())
        self.assertEqual([m["sentiment_status"] for m in scored], ["edited_after_cutoff", "review_edit_history_unknown"])
        self.assertTrue(all("p_negative" not in message for message in scored))


if __name__ == "__main__":
    unittest.main()
