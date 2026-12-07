"""Historical context must not borrow future activity or manufacture a decline."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from html.parser import HTMLParser

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ragequit.common import fingerprint
from ragequit.social import analyze_social
from ragequit.coverage import mask_criterion
from ragequit.reporting import render_report, _criterion_html
from test_social_report import dataset, at, add_pr, add_comment
from test_history_report import fixture


def context(data, inactive=True, eligible=True):
    return {'dataset_sha256': fingerprint(data), 'parameters': {}, 'observed_until': at(0),
            'authors': {'a': {'inactive': inactive, 'cadence': {'eligible': eligible}, 'last_activity': at(1000)}}}


class HistoricalSocialTests(unittest.TestCase):
    def test_historical_prs_become_evaluable_and_active_authors_keep_cutoff(self):
        data = dataset()
        for i in range(3):
            add_pr(data, i+1, opened=1020)
        old = analyze_social(data, {})['authors']['a']['h6']
        self.assertFalse(old['available'])
        new = analyze_social(data, {}, context(data))['authors']['a']
        self.assertTrue(new['h6']['triggered'])
        self.assertEqual(new['h6']['metrics']['mature_prs'], 3)
        self.assertEqual(new['reference']['anchor'], at(1000))
        for inactive, eligible in ((False, True), (True, False)):
            current = analyze_social(data, {}, context(data, inactive, eligible))['authors']['a']
            self.assertEqual(current['reference']['anchor'], at(0))
            self.assertFalse(current['h6']['available'])

    def test_future_responses_and_closures_do_not_change_historical_evidence(self):
        data = dataset()
        for i in range(3):
            add_pr(data, i+1, opened=1020, closed_at=at(999), merged_at=at(999))
            add_comment(data, i+1, 999)
        historical = analyze_social(data, {}, context(data))['authors']['a']['h6']
        self.assertEqual(historical['metrics']['unresponded_prs'], 3)
        self.assertEqual(historical['metrics']['closed_prs'], 0)
        self.assertEqual(historical['metrics']['responded_prs'], 0)
        self.assertTrue(historical['triggered'])
        add_comment(data, 1, 1000)
        historical = analyze_social(data, {}, context(data))['authors']['a']['h6']
        self.assertEqual(historical['metrics']['unresponded_prs'], 2)
        self.assertEqual(historical['metrics']['responded_prs'], 1)

    def test_immature_prs_cannot_be_called_unanswered(self):
        data = dataset()
        for i in range(3):
            add_pr(data, i+1, opened=1013)
        h = analyze_social(data, {}, context(data))['authors']['a']['h6']
        self.assertFalse(h['available'])
        self.assertEqual(h['metrics']['immature_prs_excluded'], 3)
        self.assertEqual(h['metrics']['unresponded_prs'], 0)
        for pr in data['pull_requests']:
            pr['created_at'] = at(1014)
        self.assertTrue(analyze_social(data, {}, context(data))['authors']['a']['h6']['triggered'])

    def test_h7_compares_peak_and_decline_before_last_activity(self):
        data = dataset()
        add_pr(data, 1, opened=1300)
        for d in (1200, 1150, 1100):
            add_comment(data, 1, d)
        for d in range(1031, 1043):
            add_comment(data, 1, d)
        data['commits'] = [{'actor': 'a', 'at': at(d)} for d in range(1031, 1041)]
        data['commits'] += [{'actor': 'a', 'at': at(d)} for d in (1000, 1001)]
        row = analyze_social(data, {}, context(data))['authors']['a']
        self.assertTrue(row['h7']['triggered'])
        self.assertEqual(row['h7']['metrics']['recent_commits'], 2)
        self.assertEqual(row['h7']['metrics']['decline_end'], at(1000))
        # Ten commits right up to departure: later silence must not become H7.
        data['commits'] += [{'actor': 'a', 'at': at(d)} for d in range(1002, 1010)]
        self.assertFalse(analyze_social(data, {}, context(data))['authors']['a']['h7']['triggered'])

    def test_unknown_review_after_anchor_masks_robust_not_observed_context(self):
        data = dataset()
        for i in range(3):
            add_pr(data, i+1, opened=1020)
        data['meta'].update(complete_in_declared_scope=False, complete_except_missing_reviews=True,
                            review_gaps=[{'pr_number': 99, 'http_status': 404, 'unknown_reviewers': True,
                                          'possible_start': at(900), 'possible_end': at(0)}])
        row = analyze_social(data, {}, context(data))['authors']['a']
        self.assertFalse(row['reference']['anchor_determinable'])
        self.assertTrue(row['observed_h6']['triggered'])
        self.assertFalse(row['h6']['available'])
        self.assertIn(99, row['h6']['metrics']['missing_review_prs'])

    def test_double_mask_retains_original_observed_result_and_all_gap_ids(self):
        original = {'available': True, 'triggered': True, 'reason': 'original', 'metrics': {}}
        once = mask_criterion(original, [{'pr_number': 1}], 'one')
        twice = mask_criterion(once, [{'pr_number': 2}], 'two')
        self.assertTrue(twice['metrics']['observed_available'])
        self.assertTrue(twice['metrics']['observed_triggered'])
        self.assertEqual(twice['metrics']['missing_review_prs'], [1, 2])

    def test_wrong_temporal_dataset_parameters_or_date_are_rejected(self):
        data = dataset()
        for key, value in (('dataset_sha256', 'bad'), ('parameters', {'x': 1}), ('observed_until', at(1))):
            temporal = context(data); temporal[key] = value
            with self.assertRaises(ValueError):
                analyze_social(data, {}, temporal)


class ExplainedReportTests(unittest.TestCase):
    def test_closed_intro_no_percentage_activity_and_historical_reference(self):
        data, row, temporal, params = fixture()
        row.update(inactive=True, last_commit=at(1100), last_activity=at(1000),
                   commit_gap_days=1100, all_activity_gap_days=1000,
                   social_reference={'mode': 'retrospective', 'anchor': at(1000), 'observed_until': at(0)},
                   decision_trace={'timely_h3': True, 'text_proximity_days': 30}, heuristic_compliance_percent=100)
        with tempfile.TemporaryDirectory() as folder:
            page = render_report(folder, data, [row], [], {}, params, temporal).read_text(encoding='utf-8')
        class Details(HTMLParser):
            opened = []
            def handle_starttag(self, tag, attrs):
                if tag == 'details':
                    self.opened.append(dict(attrs))
        parser = Details(); parser.feed(page)
        self.assertTrue(all('open' not in d for d in parser.opened))
        for phrase in ('Controllo di attività', 'Inattività oltre la soglia personale',
                       'Indizi testuali attivati e vicini al riferimento: H3', 'Contesto storico',
                       'Non attivata', 'Non valutabile', 'Non viene stimata una probabilità'):
            self.assertIn(phrase, page)
        self.assertNotIn('<strong>100%</strong>', page)
        self.assertNotIn('aderenza alle euristiche', page)

    def test_neutral_dominant_h3_and_custom_threshold_explained_without_rage_probability(self):
        criterion = {'available': True, 'triggered': True, 'metrics': {
            'predicted_label': 'neutral', 'p_negative': .4184, 'threshold': .27, 'age_at_anchor_days': 0}}
        page = _criterion_html('H3', criterion)
        self.assertIn('Classe prevalente del modello: neutro', page)
        self.assertIn('maggiore di 0,27', page)
        self.assertIn('non misura la rabbia', page)
        criterion['metrics']['predicted_label'] = '<img src=x onerror=bad()>'
        self.assertNotIn('<img', _criterion_html('H3', criterion))

    def test_h6_description_uses_configured_maturity_and_sample_requirements(self):
        criterion = {'available': False, 'triggered': None, 'metrics': {'min_prs': 6, 'maturity_days': 21,
                     'mature_prs': 2, 'immature_prs_excluded': 3}}
        page = _criterion_html('H6', criterion)
        self.assertIn('2, minimo 6', page)
        self.assertIn('creazione: 21 giorni', page)
        self.assertIn('troppo recenti escluse: 3', page)


if __name__ == '__main__':
    unittest.main()
