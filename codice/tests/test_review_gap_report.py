"""Missing review data stay visible and distinct from an empty review list."""
from pathlib import Path
import csv
import importlib.util
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ragequit.reporting import render_report


def dataset():
    return {"meta": {
        "repository": "owner/project", "observed_until": "2026-10-01T00:00:00Z",
        "complete_in_declared_scope": False, "complete_except_missing_reviews": True,
        "review_gaps": [{"pr_number": 17, "http_status": 404, "failed_page": 2,
            "recorded_at": "2026-10-02T00:00:00Z", "possible_start": "2026-09-01T00:00:00Z",
            "possible_end": "2026-10-01T00:00:00Z", "unknown_reviewers": True,
            "endpoint": "https://api.github.com/repos/owner/project/pulls/17/reviews?per_page=100&page=2",
            "html_url": "https://github.com/owner/project/pull/17"}],
        "review_coverage": {"pull_requests_total": 10, "pull_requests_complete": 9,
                            "pull_requests_with_gaps": 1, "known_reviews": 37, "missing_reviews": None}},
        "actors": {"a": {"login": "author"}}}


def row():
    return {"actor": "a", "login": "author", "identity": "github_user_id", "commits": 12,
            "classification": "non_valutabile_review_mancanti",
            "observed_classification": "candidato_abbandono_con_segnali_negativi",
            "review_data_uncertain": True, "missing_review_prs": [17],
            "data_quality_note": "Una review ignota può modificare la valutazione finale.",
            "heuristic_compliance_percent": None,
            "heuristics": {"H1": {"available": True, "triggered": True},
                           "H3": {"available": False, "triggered": None,
                                  "reason": "Review mancanti: testo finale sconosciuto.",
                                  "metrics": {"observed_triggered": True, "observed_available": True}}}}


class ReviewGapReportTests(unittest.TestCase):
    def render(self, data=None, rows=None):
        with tempfile.TemporaryDirectory() as directory:
            return render_report(directory, data or dataset(), rows or [row()], [], {}, {}).read_text(encoding="utf-8")

    def test_gap_banner_counts_pull_requests_and_preserves_unknown_review_count(self):
        page = self.render()
        self.assertIn("9 su 10 pull request", page)
        self.assertIn("non una percentuale delle review", page)
        self.assertIn("Il numero delle review mancanti e i loro autori sono sconosciuti", page)
        self.assertIn("HTTP 404 non equivale a un elenco vuoto restituito con HTTP 200", page)
        self.assertIn('href="https://github.com/owner/project/pull/17"', page)
        self.assertIn('href="https://api.github.com/repos/owner/project/pulls/17/reviews?per_page=100&amp;page=2"', page)
        self.assertIn("pagina 2", page)
        self.assertIn("01/09/2026", page)

    def test_final_category_stays_non_evaluable_and_observed_label_is_provisional(self):
        page = self.render()
        self.assertIn('class="author-card non-valutabile"', page)
        self.assertIn("Non valutabile: review non recuperabili", page)
        self.assertIn("Segnale sui dati osservati — provvisorio", page)
        self.assertIn("Possibile abbandono con segnali negativi", page)
        self.assertIn('<strong>Non valutabile</strong>', page)
        self.assertIn("Criterio sui soli dati osservati (provvisorio)", page)
        self.assertIn('data-default="tutti"', page)

    def test_uncertain_score_cannot_be_shown_even_if_upstream_retains_old_percentage(self):
        example = row()
        example["heuristic_compliance_percent"] = 85
        page = self.render(rows=[example])
        self.assertIn('<strong>Non valutabile</strong>', page)
        self.assertNotIn('<strong>85%</strong>', page)

    def test_determinate_category_can_keep_available_criteria_score_with_quality_note(self):
        example = row()
        example.update({"classification": "nessun_segnale_combinato", "review_data_uncertain": False,
                        "review_evidence_incomplete": True, "heuristic_compliance_percent": 50,
                        "data_quality_note": "H3 non valutabile; nessuna anomalia sui commit."})
        page = self.render(rows=[example])
        self.assertNotIn('<strong>50%</strong>', page)
        self.assertIn('<strong>Esito descrittivo</strong>', page)
        self.assertIn("H3 non valutabile; nessuna anomalia sui commit.", page)
        self.assertNotIn("Segnale sui dati osservati — provvisorio:", page)

    def test_untrusted_gap_details_and_quality_are_escaped_and_links_allowlisted(self):
        data = dataset()
        data["meta"]["review_gaps"][0].update({"endpoint": 'javascript:alert("x")',
            "html_url": "https://token@github.com/owner/project/pull/17", "recorded_at": "<svg onload=alert(1)>"})
        example = row()
        example["data_quality_note"] = '<script>alert("x")</script>'
        page = self.render(data, [example])
        self.assertNotIn('href="javascript:', page)
        self.assertNotIn('href="https://token@github.com', page)
        self.assertNotIn('<script>alert(', page)
        self.assertNotIn('<svg onload=', page)
        self.assertIn('&lt;script&gt;alert(', page)

    def test_complete_empty_review_list_does_not_create_gap_notice(self):
        data = dataset()
        data["meta"].update({"complete_in_declared_scope": True, "review_gaps": []})
        example = {"actor": "a", "classification": "nessun_segnale_combinato", "heuristic_compliance_percent": 0}
        page = self.render(data, [example])
        self.assertNotIn("Raccolta con lacune", page)
        self.assertIn("Completa nel perimetro dichiarato", page)
        self.assertNotIn('<strong>0%</strong>', page)
        self.assertIn('<strong>Esito descrittivo</strong>', page)

    def test_exports_preserve_quality_observed_category_and_parent_provenance(self):
        spec = importlib.util.spec_from_file_location("review_gap_stage08", ROOT / "08_genera_report.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        data, results = dataset(), [row()]
        class Experiment:
            def __init__(self, path):
                self.path = path
                self.params = {}
                self.config = {"parent_experiment": {"path": "original", "code_sha256": "original-code"},
                               "method_version": "1.2.0", "code_sha256": "new-code"}
                self.marked = []
            def read(self, number):
                return {3: data, 4: {}, 5: {"messages": [], "model": {}}, 6: {}, 7: {"results": results}}[number]
            def state(self):
                return {}
            def mark(self, number):
                self.marked.append(number)
        with tempfile.TemporaryDirectory() as directory:
            experiment = Experiment(Path(directory))
            module.run(experiment)
            with (experiment.path / "autori.csv").open(encoding="utf-8-sig", newline="") as stream:
                authors = list(csv.DictReader(stream))
            with (experiment.path / "revisione_manuale.csv").open(encoding="utf-8-sig", newline="") as stream:
                manual = list(csv.DictReader(stream))
            manifest = json.loads((experiment.path / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(authors[0]["classification"], "non_valutabile_review_mancanti")
            self.assertEqual(manual[0]["observed_classification"], "candidato_abbandono_con_segnali_negativi")
            self.assertIn("17", authors[0]["missing_review_prs"])
            self.assertEqual(authors[0]["missing_review_pr_count"], "1")
            self.assertIsNone(manifest["data_quality"]["missing_review_count"])
            self.assertEqual(manifest["provenance"]["parent_experiment"]["path"], "original")
            self.assertEqual(manifest["data_quality"]["authors_with_review_uncertainty"], 1)
            self.assertEqual(experiment.marked, [8])
            (experiment.path / "revisione_manuale.csv").write_text("Annotazione umana conservata", encoding="utf-8")
            module.run(experiment)
            self.assertEqual((experiment.path / "revisione_manuale.csv").read_text(encoding="utf-8"), "Annotazione umana conservata")


if __name__ == "__main__":
    unittest.main()
