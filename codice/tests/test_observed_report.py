"""Method 1.4 presents useful observed outcomes without claiming completeness."""
from copy import deepcopy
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
from test_review_gap_report import dataset, row as legacy_row


def observed_row():
    criteria = {f"H{n}": {"available": False, "triggered": None,
                         "reason": "Dati osservati insufficienti."} for n in range(1, 8)}
    criteria["H1"] = {"available": True, "triggered": True, "reason": "Pausa oltre la soglia storica."}
    criteria["H3"] = {"available": True, "triggered": True, "reason": "Ultimo testo osservato negativo."}
    robust = deepcopy(criteria)
    robust["H3"] = {"available": False, "triggered": None,
                    "reason": "Una review ignota potrebbe contenere un testo più recente."}
    return {"actor": "a", "login": "author", "identity": "github_user_id", "commits": 12,
            "classification": "candidato_abbandono_con_segnali_negativi",
            "observed_classification": "candidato_abbandono_con_segnali_negativi",
            "assessment_status": "provisional_incomplete_reviews",
            "robust_classification": "non_valutabile_review_mancanti",
            "reasons": ["Assenza e negatività presenti nei dati recuperati."],
            "robust_reasons": ["Una review mancante potrebbe cambiare l'ultima attività."],
            "review_data_uncertain": True, "review_evidence_incomplete": True,
            "missing_review_prs": [17], "heuristic_compliance_percent": 100,
            "heuristic_active_count": 2, "heuristic_available_count": 2,
            "heuristic_coverage_percent": 200 / 7,
            "observed_score_percent": 100, "observed_active_count": 2, "observed_available_count": 2,
            "observed_coverage_percent": 200 / 7, "robust_score_percent": None,
            "robust_active_count": 1, "robust_available_count": 1, "robust_coverage_percent": 100 / 7,
            "heuristics": criteria, "robust_heuristics": robust}


class ObservedReportTests(unittest.TestCase):
    def render(self, rows=None, data=None):
        with tempfile.TemporaryDirectory() as directory:
            return render_report(directory, data or dataset(), rows or [observed_row()], [], {}, {}).read_text(encoding="utf-8")

    def test_provisional_candidate_is_primary_with_counts_and_no_percentage(self):
        page = self.render()
        self.assertIn('class="author-card abbandono"', page)
        self.assertNotIn('class="author-card non-valutabile"', page)
        self.assertIn('data-default="valutati"', page)
        self.assertIn('class="stat red"><strong>1</strong>', page)
        self.assertIn("Valutazione provvisoria — dati incompleti", page)
        self.assertNotIn('<strong>100%</strong>', page)
        self.assertIn('<strong>Da verificare</strong>', page)
        self.assertIn("Valutazione sui dati osservati", page)
        self.assertIn("2 attivate / 2 valutabili · 5 non valutabili", page)
        self.assertIn("Non viene stimata una probabilità di abbandono", page)
        self.assertIn("La categoria deriva dalla combinazione delle regole", page)
        self.assertIn("1 esiti provvisori per dati incompleti", page)
        self.assertIn("Che cosa le lacune potrebbero cambiare", page)
        self.assertIn("Valutazione conservativa:", page)
        self.assertIn("Non valutabile: review non recuperabili", page)
        self.assertIn("sensibili alle lacune: H3", page)
        self.assertIn("Il report dà comunque un esito sui dati osservati", page)
        self.assertNotIn("Percentuale complessiva sospesa", page)

    def test_provisional_filter_preserves_category_and_is_independent(self):
        other = observed_row()
        other.update(actor="b", login="other", classification="inattivo_causa_non_determinabile")
        page = self.render([observed_row(), other])
        self.assertIn('data-group="abbandono" data-assessment="provvisorio"', page)
        self.assertIn('data-group="altri" data-assessment="provvisorio"', page)
        self.assertIn('<option value="provvisori">', page)
        self.assertIn("selected==='valutati'&&group!=='non-valutabile'", page)
        self.assertIn("selected==='provvisori'&&card.dataset.assessment==='provvisorio'", page)
        self.assertIn("2 esiti provvisori per dati incompleti", page)

    def test_legacy_uncertain_score_remains_suppressed_without_explicit_new_status(self):
        example = legacy_row()
        example["heuristic_compliance_percent"] = 100
        page = self.render([example])
        self.assertIn('class="author-card non-valutabile"', page)
        self.assertNotIn('<strong>100%</strong>', page)
        self.assertNotIn('<strong>100%</strong>', page)
        self.assertNotIn('class="provisional-badge"', page)

    def test_provisional_status_cannot_score_an_observed_exclusion(self):
        example = observed_row()
        example.update(classification="non_valutabile_progetto_inattivo", heuristic_compliance_percent=None)
        page = self.render([example])
        self.assertIn('class="author-card non-valutabile"', page)
        self.assertIn("Non valutabile: progetto inattivo", page)
        self.assertNotIn('<strong>100%</strong>', page)
        self.assertNotIn('<strong>100%</strong>', page)

    def test_complete_outcome_remains_unchanged(self):
        example = observed_row()
        example.update(assessment_status="determinate", review_data_uncertain=False,
                       review_evidence_incomplete=False, classification="nessun_segnale_combinato",
                       heuristic_compliance_percent=50)
        data = dataset()
        data["meta"].update(complete_in_declared_scope=True, review_gaps=[])
        page = self.render([example], data)
        self.assertNotIn('<strong>50%</strong>', page)
        self.assertIn('<strong>Esito descrittivo</strong>', page)
        self.assertNotIn('class="provisional-badge"', page)
        self.assertNotIn("Raccolta con lacune", page)
        self.assertNotIn("Che cosa le lacune potrebbero cambiare", page)

    def test_no_scored_text_is_unknown_and_zero_available_index_is_not_zero_percent(self):
        example = observed_row()
        example["heuristics"] = {f"H{n}": {"available": False, "triggered": None} for n in range(1, 8)}
        page = self.render([example])
        self.assertNotIn('<strong>100%</strong>', page)
        self.assertNotIn('<strong>100%</strong>', page)
        self.assertNotIn('<strong>0%</strong>', page)
        self.assertIn("0 attivate / 0 valutabili · 7 non valutabili", page)
        self.assertIn("Nessun estratto disponibile. Questo non implica un sentiment neutro", page)

    def test_status_does_not_hide_untrusted_reason_and_names_escaping(self):
        example = observed_row()
        example.update(name='<svg onload="bad()">', robust_reasons=['<script>alert("x")</script>'],
                       reasons=['<b>text</b>'])
        page = self.render([example])
        self.assertNotIn('<svg onload=', page)
        self.assertNotIn('<script>alert(', page)
        self.assertNotIn('<b>text</b>', page)
        self.assertIn('&lt;script&gt;alert(', page)
        self.assertIn('&lt;b&gt;text&lt;/b&gt;', page)

    def test_partial_but_determinate_outcome_does_not_become_provisional(self):
        example = observed_row()
        example.update(assessment_status="determinate_with_incomplete_review_evidence",
                       review_data_uncertain=False, classification="nessun_segnale_combinato",
                       heuristic_compliance_percent=25)
        page = self.render([example])
        self.assertNotIn('<strong>25%</strong>', page)
        self.assertIn('<strong>Esito descrittivo</strong>', page)
        self.assertNotIn('class="provisional-badge"', page)
        self.assertIn('data-assessment="ordinario"', page)

    def test_csv_and_manifest_separate_primary_conservative_and_provisional_status(self):
        spec = importlib.util.spec_from_file_location("observed_stage08", ROOT / "08_genera_report.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        data, results = dataset(), [observed_row()]

        class Experiment:
            def __init__(self, path):
                self.path = path
                self.params = {}
                self.config = {"method_version": "1.4.0", "code_sha256": "test-source",
                               "parent_experiment": {"path": "old-method"}}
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
            self.assertEqual(authors[0]["classification"], "candidato_abbandono_con_segnali_negativi")
            self.assertEqual(authors[0]["robust_classification"], "non_valutabile_review_mancanti")
            self.assertEqual(authors[0]["assessment_status"], "provisional_incomplete_reviews")
            self.assertEqual(authors[0]["robust_score_percent"], "")
            self.assertEqual(authors[0]["observed_score_percent"], "100")
            self.assertIn("non probabilità", authors[0]["score_interpretation"])
            self.assertEqual(json.loads(authors[0]["primary_criterion_states"])["H3"], "attivata")
            self.assertEqual(json.loads(authors[0]["robust_criterion_states"])["H3"], "non_valutabile")
            self.assertEqual(manual[0]["assessment_status"], "provisional_incomplete_reviews")
            self.assertEqual(manifest["classification_counts"], {"candidato_abbandono_con_segnali_negativi": 1})
            self.assertEqual(manifest["robust_classification_counts"], {"non_valutabile_review_mancanti": 1})
            self.assertEqual(manifest["assessment_status_counts"], {"provisional_incomplete_reviews": 1})
            self.assertEqual(manifest["data_quality"]["authors_with_provisional_observed_outcome"], 1)
            self.assertEqual(experiment.marked, [8])
            (experiment.path / "revisione_manuale.csv").write_text("Annotazione da conservare", encoding="utf-8")
            module.run(experiment)
            self.assertEqual((experiment.path / "revisione_manuale.csv").read_text(encoding="utf-8"), "Annotazione da conservare")


if __name__ == "__main__":
    unittest.main()
