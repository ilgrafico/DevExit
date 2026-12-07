"""Meaningful boundary checks for observable social signals and offline reporting."""
import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ragequit.social import analyze_social, validate_social_parameters
from ragequit.reporting import render_report, _safe_github_url


T = datetime(2026, 10, 1, tzinfo=timezone.utc)


def at(days):
    return (T - timedelta(days=days)).isoformat().replace("+00:00", "Z")


def dataset():
    return {"meta": {"observed_until": at(0), "complete_in_declared_scope": True,
                     "repository": "owner/project", "private": True},
            "actors": {"a": {"id": "a", "login": "author", "bot": False},
                       "b": {"id": "b", "login": "reviewer", "bot": False},
                       "bot": {"id": "bot", "login": "ci[bot]", "bot": True}},
            "commits": [], "messages": [], "pull_requests": []}


def add_pr(data, number, opened=20, **extras):
    data["pull_requests"].append({"number": number, "actor": "a", "created_at": at(opened),
                                  "closed_at": None, "merged_at": None, "url": f"https://github.com/owner/project/pull/{number}", **extras})


def add_comment(data, pr, days, actor="b", kind="issue_comment"):
    data["messages"].append({"id": str(len(data["messages"]) + 1), "actor": actor, "at": at(days),
                             "kind": kind, "thread_number": pr, "text": "Review comment"})


class SocialTests(unittest.TestCase):
    def test_lone_wolf_requires_technical_activity_and_complete_scope(self):
        data = dataset()
        data["commits"] = [{"actor": "a", "at": at(n)} for n in range(1, 7)]
        result = analyze_social(data, {})["authors"]["a"]
        self.assertTrue(result["h5"]["triggered"])
        self.assertFalse(result["h6"]["available"])
        self.assertIsNone(result["h6"]["triggered"])
        data["meta"]["complete_in_declared_scope"] = False
        self.assertIsNone(analyze_social(data, {})["authors"]["a"]["h5"]["triggered"])

    def test_radio_silence_ignores_future_bot_and_self_responses(self):
        data = dataset()
        for number in (1, 2, 3):
            add_pr(data, number)
            add_comment(data, number, 10, actor="a")
            add_comment(data, number, 10, actor="bot")
            add_comment(data, number, -1)
        h6 = analyze_social(data, {})["authors"]["a"]["h6"]
        self.assertTrue(h6["triggered"])
        self.assertEqual(h6["metrics"]["unresponded_prs"], 3)
        self.assertIsNone(h6["metrics"]["median_first_response_days"])

    def test_first_human_response_and_merge_state_at_cutoff(self):
        data = dataset()
        for number in (1, 2, 3):
            add_pr(data, number, closed_at=at(-1))
            add_comment(data, number, 10, actor="bot")
            add_comment(data, number, 18, kind="review")
            add_comment(data, number, 2)
        h6 = analyze_social(data, {})["authors"]["a"]["h6"]
        self.assertEqual(h6["metrics"]["median_first_response_days"], 2)
        self.assertEqual(h6["metrics"]["closed_prs"], 0)
        self.assertFalse(h6["triggered"])
        for pr in data["pull_requests"]:
            pr["closed_at"] = at(1)
        self.assertTrue(analyze_social(data, {})["authors"]["a"]["h6"]["metrics"]["often_unmerged"])

    def test_new_prs_are_censored_and_missing_metadata_unavailable(self):
        data = dataset()
        for number in (1, 2, 3):
            add_pr(data, number, opened=1)
        self.assertFalse(analyze_social(data, {})["authors"]["a"]["h6"]["available"])
        del data["pull_requests"]
        self.assertIn("Metadati", analyze_social(data, {})["authors"]["a"]["h6"]["reason"])

    def test_unknown_response_identity_and_state_are_not_negative_evidence(self):
        data = dataset()
        for number in (1, 2, 3):
            add_pr(data, number, closed_at=at(1), state_at_cutoff_uncertain=True)
            add_comment(data, number, 15, actor=None)
        h6 = analyze_social(data, {})["authors"]["a"]["h6"]
        self.assertFalse(h6["available"])
        self.assertEqual(h6["metrics"]["unknown_response_prs"], 3)
        self.assertEqual(h6["metrics"]["closed_prs"], 0)
        for message in data["messages"]:
            message["actor"] = "b"
        h6 = analyze_social(data, {})["authors"]["a"]["h6"]
        self.assertFalse(h6["triggered"])
        self.assertEqual(h6["metrics"]["uncertain_pr_states"], 3)
        self.assertEqual(h6["metrics"]["closed_prs"], 0)

    def test_overload_needs_ordered_increase_then_slowdown(self):
        data = dataset()
        add_pr(data, 1, opened=300)
        for days in (200, 150, 100):
            add_comment(data, 1, days)
        for days in range(31, 43):
            add_comment(data, 1, days)
        data["commits"] = [{"actor": "a", "at": at(n)} for n in range(31, 41)]
        data["commits"].extend({"actor": "a", "at": at(n)} for n in range(1, 3))
        h7 = analyze_social(data, {})["authors"]["a"]["h7"]
        self.assertTrue(h7["triggered"])
        self.assertEqual(h7["metrics"]["incoming_ratio"], 24)
        self.assertEqual(h7["metrics"]["commit_fraction_after_peak"], 0.2)
        data["commits"].extend({"actor": "a", "at": at(n)} for n in range(5, 15))
        self.assertFalse(analyze_social(data, {})["authors"]["a"]["h7"]["triggered"])

    def test_only_pr_threads_and_unique_events_count(self):
        data = dataset()
        add_pr(data, 1)
        add_comment(data, 1, 15)
        data["messages"].append(copy.deepcopy(data["messages"][0]))
        add_comment(data, 999, 1)
        add_comment(data, 1, 30)  # Before opening: invalid event.
        data["commits"] = [{"actor": "b", "at": at(n)} for n in range(1, 7)]
        h5 = analyze_social(data, {})["authors"]["b"]["h5"]
        self.assertEqual(h5["metrics"]["outgoing_pr_communications"], 1)

    def test_invalid_parameters_rejected(self):
        for overrides in ({"social_window_days": 0}, {"social_window_days": 1.5},
                          {"social_ignore_days": float("nan")}, {"social_overload_ratio": 1},
                          {"social_ignored_share": 1.2}, {"social_min_prs": True}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                validate_social_parameters(overrides)


class ReportTests(unittest.TestCase):
    def test_report_escapes_all_untrusted_content_and_keeps_null_distinct(self):
        data = dataset()
        data["meta"]["repository"] = '<img src=x onerror="alert(1)">__CARDS__'
        rows = [{"actor": "a", "login": 'author\" onclick=\"alert(1)',
                 "name": "</script><script>alert('x')</script>",
                 "classification": "segnale_precoce_da_verificare", "heuristic_compliance_percent": None,
                 "reasons": ["<b>not HTML</b>"],
                 "evidence": [{"at": at(1), "url": "javascript:alert(1)", "excerpt": "<svg onload=alert(1)>"}],
                 "heuristics": {"H1": {"available": True, "triggered": False, "reason": "Safe"}}}]
        with tempfile.TemporaryDirectory() as folder:
            page = render_report(folder, data, rows, [], {"name": "<script>model</script>"}, {}, {}, {}).read_text(encoding="utf-8")
        self.assertNotIn('<script>alert', page)
        self.assertNotIn('<img src=x', page)
        self.assertNotIn('href="javascript:', page)
        self.assertNotIn('<svg onload', page)
        self.assertIn('&lt;svg onload', page)
        self.assertIn('<strong>Da verificare</strong>', page)
        self.assertIn('0 attivate / 1 valutabili · 6 non valutabili', page)
        self.assertIn('Repository privato', page)
        self.assertIn('__CARDS__', page)  # Input marker is not evaluated a second time.

    def test_zero_percent_and_valid_link_preserved(self):
        data = dataset()
        rows = [{"actor": "a", "classification": "nessun_segnale_combinato", "heuristic_compliance_percent": 0,
                 "evidence": [{"url": "https://github.com/owner/repo/pull/1#issuecomment-1", "excerpt": "A & B"}]}]
        with tempfile.TemporaryDirectory() as folder:
            page = render_report(folder, data, rows, [], {}, {}, {}, {}).read_text(encoding="utf-8")
        self.assertNotIn('<strong>0%</strong>', page)
        self.assertIn('<strong>Esito descrittivo</strong>', page)
        self.assertIn('href="https://github.com/owner/repo/pull/1#issuecomment-1"', page)
        self.assertIn('A &amp; B', page)
        self.assertIn('data-default="tutti"', page)

    def test_link_allowlist_rejects_lookalikes_and_credentials(self):
        for url in ("javascript:alert(1)", "https://github.com.evil.test/", "https://github.com@evil.test/",
                    "https://token@github.com/owner/repo", "http://github.com/owner/repo", "https://github.com:8443/",
                    "https://github.com\\@evil.test/", "https://github.com/\nfoo"):
            with self.subTest(url=url):
                self.assertIsNone(_safe_github_url(url))
        self.assertEqual(_safe_github_url("https://github.com/owner/repo"), "https://github.com/owner/repo")

    def test_current_pipeline_names_model_identity_and_synthetic_warning(self):
        data = dataset()
        data["meta"]["synthetic"] = True
        rows = [{"actor": "a", "login": "alpha", "classification": "segnale_precoce_da_verificare",
                 "heuristic_compliance_percent": 100, "heuristic_active_count": 1},
                {"actor": "b", "login": "beta", "classification": "segnale_precoce_da_verificare",
                 "heuristic_compliance_percent": 70, "heuristic_active_count": 4}]
        with tempfile.TemporaryDirectory() as folder:
            for filename in ("07_risultati.json", "autori.csv", "revisione_manuale.csv", "manifest.json"):
                (Path(folder) / filename).write_text("", encoding="utf-8")
            page = render_report(folder, data, rows, [], {"model_id": "example/codebert", "backend": "transformers"}, {}, {}, {}).read_text(encoding="utf-8")
        self.assertIn('<strong>Modello del sentiment:</strong> example/codebert', page)
        self.assertIn('DATI SINTETICI DI VERIFICA', page)
        self.assertIn('href="07_risultati.json"', page)
        self.assertIn('href="autori.csv"', page)
        self.assertIn('href="revisione_manuale.csv"', page)
        self.assertLess(page.index('<h3>beta</h3>'), page.index('<h3>alpha</h3>'))


if __name__ == "__main__":
    unittest.main()
