"""Report and exports distinguish full observed history from cadence baseline."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ragequit.reporting import history_details, render_report


def fixture():
    data = {"meta": {"repository": "owner/project", "observed_until": "2026-10-01T00:00:00Z",
                     "complete_in_declared_scope": True}, "actors": {"a": {"login": "author"}}}
    row = {"actor": "a", "login": "author", "identity": "github_user_id", "commits": 136,
           "classification": "inattivo_causa_non_determinabile", "heuristics": {}}
    cadence = {"eligible": True, "eligible_reason": "Storia osservata sufficiente.",
               "requirements": {"min_active_days": 5, "min_span_days": 90, "min_active_months": 3},
               "history_active_days": 68, "history_span_days": 2300, "history_active_months": 30,
               "recent_profile_sufficient": False, "baseline_source": "fullhistory", "baseline_window_days": 365,
               "baseline_start": "2018-01-01T00:00:00Z", "baseline_end": "2024-04-19T00:00:00Z",
               "baseline_reason": "La finestra recente non basta: si conserva la storia completa.",
               "active_days": 68, "span_days": 2300, "active_months": 30, "baseline_gap_samples": 67,
               "baseline_completed_gaps_days": [1, 90, 600], "absence_threshold": 180}
    return data, row, {"authors": {"a": {"cadence": cadence}}}, {"min_active_days": 5, "min_history_span": 90, "history_days": 365}


class HistoryReportTests(unittest.TestCase):
    def render(self, values=None):
        data, row, temporal, params = values or fixture()
        with tempfile.TemporaryDirectory() as directory:
            return render_report(directory, data, [row], [], {}, params, temporal).read_text(encoding="utf-8")

    def test_full_history_admission_shows_configured_five_day_rule(self):
        page = self.render()
        self.assertIn("almeno 5 giorni distinti", page)
        self.assertIn("68 osservati / 5 richiesti", page)
        self.assertIn("2300 osservati / 90 richiesti", page)
        self.assertIn("30 osservati / 3 richiesti", page)
        self.assertIn("Storia completa sufficiente:</strong> Sì", page)
        self.assertIn("1 autore su 1", page)
        self.assertIn("Non viene stimata una probabilità di abbandono", page)

    def test_custom_twelve_day_requirement_is_not_replaced_by_five(self):
        values = fixture()
        values[2]["authors"]["a"]["cadence"]["requirements"]["min_active_days"] = 12
        values[3]["min_active_days"] = 12
        page = self.render(values)
        self.assertIn("almeno 12 giorni distinti", page)
        self.assertIn("68 osservati / 12 richiesti", page)
        self.assertNotIn("almeno 5 giorni distinti", page)

    def test_recent_baseline_metrics_are_distinct_from_full_history(self):
        values = fixture()
        cadence = values[2]["authors"]["a"]["cadence"]
        cadence.update({"baseline_source": "recent365", "baseline_window_days": 180,
                        "recent_profile_sufficient": True, "active_days": 7, "span_days": 120,
                        "active_months": 4, "baseline_gap_samples": 6,
                        "baseline_start": "2024-01-01T00:00:00Z"})
        page = self.render(values)
        self.assertIn("68 osservati / 5 richiesti", page)
        self.assertIn("Finestra recente di 180 giorni", page)
        self.assertIn("Giorni attivi nel periodo di riferimento</dt><dd>7", page)
        self.assertIn("Pause storiche completate incluse</dt><dd>6", page)
        self.assertIn("Soglia personale di assenza: <strong>180 giorni", page)
        self.assertIn("La pausa corrente fino alla data di osservazione non entra", page)

    def test_insufficient_history_is_explained_without_inventing_a_threshold(self):
        values = fixture()
        cadence = values[2]["authors"]["a"]["cadence"]
        cadence.update({"eligible": False, "history_active_days": 1, "history_span_days": 0,
                        "history_active_months": 1, "eligible_reason": "Un solo giorno attivo: richiesti almeno 5."})
        cadence.pop("absence_threshold")
        page = self.render(values)
        self.assertIn("1 osservati / 5 richiesti", page)
        self.assertIn("Un solo giorno attivo: richiesti almeno 5.", page)
        self.assertIn("Soglia personale di assenza non stimata: storia insufficiente", page)
        self.assertIn("H1, H2 e gli altri criteri restano non valutabili", page)

    def test_old_missing_fields_remain_compatible_without_reinterpreting_old_data(self):
        values = fixture()
        values[2]["authors"]["a"]["cadence"] = {"eligible": True, "active_days": 12, "span_days": 150}
        page = self.render(values)
        self.assertNotIn("Come viene valutata la storia personale?", page)
        self.assertNotIn("Storia completa sufficiente", page)
        self.assertEqual(history_details(values[1], values[2], values[3]), {})
        self.assertIn("Sviluppatori e motivazioni", page)

    def test_history_reasons_period_and_unrecognized_source_are_escaped(self):
        values = fixture()
        cadence = values[2]["authors"]["a"]["cadence"]
        cadence.update({"eligible_reason": '<script>alert("reason")</script>',
                        "baseline_reason": '<img src=x onerror=alert(1)>',
                        "baseline_source": '<svg onload=alert(1)>', "baseline_start": '<b>data</b>'})
        page = self.render(values)
        self.assertNotIn('<script>alert(', page)
        self.assertNotIn('<svg onload=', page)
        self.assertNotIn('<img src=x', page)
        self.assertIn('&lt;script&gt;alert(', page)
        self.assertIn('&lt;b&gt;data&lt;/b&gt;', page)

    def test_exports_contain_cohort_baseline_and_keep_human_annotations(self):
        spec = importlib.util.spec_from_file_location("history_stage08", ROOT / "08_genera_report.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        data, row, temporal, params = fixture()

        class Experiment:
            def __init__(self, path):
                self.path = path
                self.params = params
                self.config = {"method_version": "1.3.0", "code_sha256": "test-code"}
                self.marked = []
            def read(self, number):
                return {3: data, 4: temporal, 5: {"messages": [], "model": {}},
                        6: {}, 7: {"results": [row]}}[number]
            def state(self):
                return {}
            def mark(self, number):
                self.marked.append(number)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            experiment = Experiment(output)
            module.run(experiment)
            with (output / "autori.csv").open(encoding="utf-8-sig", newline="") as stream:
                exported = next(csv.DictReader(stream))
            self.assertEqual(exported["history_active_days"], "68")
            self.assertEqual(exported["baseline_source"], "fullhistory")
            self.assertEqual(exported["baseline_gap_samples"], "67")
            self.assertEqual(json.loads(exported["history_requirements"])["min_active_days"], 5)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["personal_history"]["authors_with_sufficient_history"], 1)
            self.assertEqual(manifest["personal_history"]["baseline_source_counts"], {"fullhistory": 1})
            review = output / "revisione_manuale.csv"
            with review.open(encoding="utf-8-sig", newline="") as stream:
                annotated = next(csv.DictReader(stream))
            self.assertEqual(annotated["history_active_days"], "68")
            review.write_text("annotazioni umane conservate", encoding="utf-8")
            module.run(experiment)
            self.assertEqual(review.read_text(encoding="utf-8"), "annotazioni umane conservate")
            self.assertEqual(experiment.marked, [8, 8])


if __name__ == "__main__":
    unittest.main()
