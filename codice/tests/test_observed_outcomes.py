"""Esiti provvisori verificabili, senza inventare review o probabilità.

I casi sintetici controllano la differenza tra evidenze osservate e una
conclusione che resterebbe valida con review di autori e contenuti ignoti.
"""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ragequit.classification import classify_dataset
from ragequit.common import DAY, dt, iso
from ragequit.configuration import parameters
from ragequit.social import analyze_social
from ragequit.temporal import analyze_temporal
from test_pipeline import data_fixture
from test_review_gap_policy import add_gap, other_owner_gap
from test_social_report import dataset, add_pr, add_comment, at


def classified(data, temporal=None, social=None):
    p = parameters()
    return {row['actor']: row for row in classify_dataset(
        data, temporal or analyze_temporal(data, p), data['messages'], p,
        social or analyze_social(data, p))}


class ObservedOutcomeTests(unittest.TestCase):
    def test_available_negative_evidence_produces_provisional_candidate(self):
        data = other_owner_gap()
        before = deepcopy(data)
        row = classified(data)['gh:1']
        self.assertEqual(row['classification'], 'candidato_abbandono_con_segnali_negativi')
        self.assertEqual(row['classification'], row['observed_classification'])
        self.assertEqual(row['assessment_status'], 'provisional_incomplete_reviews')
        self.assertEqual(row['robust_classification'], 'non_valutabile_review_mancanti')
        self.assertTrue(row['heuristics']['H3']['triggered'])
        self.assertFalse(row['robust_heuristics']['H3']['available'])
        self.assertIsNone(row['robust_heuristics']['H3']['triggered'])
        self.assertTrue(row['requires_manual_review'])
        self.assertTrue(row['review_data_uncertain'])
        self.assertIsNone(row['robust_score_percent'])
        self.assertIsNone(row['paper_inspired_proxy'])
        self.assertEqual(data, before)
        self.assertFalse(data['meta']['complete_in_declared_scope'])

    def test_inactivity_without_negative_text_is_still_an_observed_outcome(self):
        data = other_owner_gap()
        data['messages'][0]['p_negative'] = .1
        row = classified(data)['gh:1']
        self.assertEqual(row['classification'], 'inattivo_causa_non_determinabile')
        self.assertEqual(row['assessment_status'], 'provisional_incomplete_reviews')
        self.assertFalse(row['heuristics']['H3']['triggered'])
        self.assertTrue(row['requires_manual_review'])
        self.assertIn('mancano segnali testuali', ' '.join(row['reasons']))

    def test_index_counts_only_available_observed_indicators_and_discloses_denominator(self):
        row = classified(other_owner_gap())['gh:1']
        hs = row['heuristics']
        known = sum(h['available'] for h in hs.values())
        active = sum(bool(h['available'] and h['triggered']) for h in hs.values())
        self.assertEqual(row['heuristic_available_count'], known)
        self.assertEqual(row['heuristic_active_count'], active)
        self.assertEqual(row['heuristic_compliance_percent'], round(100 * active / known, 1))
        self.assertEqual(row['observed_score_percent'], row['heuristic_compliance_percent'])
        self.assertEqual(row['observed_available_count'], known)
        self.assertEqual(row['heuristic_total'], 7)
        self.assertEqual(row['heuristic_coverage_percent'], round(100 * known / 7, 1))
        self.assertIn('Non è una probabilità', row['scoring_explanation'])
        self.assertNotIn('probability', row)

    def test_complete_dataset_keeps_original_outcome_and_evidence(self):
        data = data_fixture()
        row = classified(data)['gh:1']
        self.assertEqual(row['classification'], 'candidato_abbandono_con_segnali_negativi')
        self.assertEqual(row['assessment_status'], 'determinate')
        self.assertEqual(row['heuristics'], row['robust_heuristics'])
        self.assertEqual(row['heuristic_compliance_percent'], row['robust_score_percent'])
        self.assertEqual(row['observed_score_percent'], row['robust_score_percent'])
        self.assertFalse(row['review_data_uncertain'])
        self.assertTrue(row['paper_inspired_proxy'])

    def test_unscoped_partial_data_do_not_get_a_provisional_ragequit_assessment(self):
        data = other_owner_gap()
        data['meta']['complete_except_missing_reviews'] = False
        row = classified(data)['gh:1']
        self.assertEqual(row['classification'], 'non_valutabile_raccolta_parziale')
        self.assertEqual(row['assessment_status'], 'not_evaluable')
        self.assertIsNone(row['heuristic_compliance_percent'])
        self.assertFalse(row['review_data_uncertain'])

    def test_structural_history_exclusion_remains_even_with_review_gaps(self):
        row = classified(other_owner_gap())['gh:2']
        self.assertEqual(row['classification'], 'storia_insufficiente')
        self.assertEqual(row['robust_classification'], 'storia_insufficiente')
        self.assertEqual(row['assessment_status'], 'not_evaluable')
        self.assertIsNone(row['heuristic_compliance_percent'])
        self.assertFalse(row['review_data_uncertain'])

    def test_recent_known_commit_keeps_a_stable_category_and_strict_indicator_index(self):
        data = other_owner_gap()
        until = dt(data['meta']['observed_until'])
        data['commits'] = [{'sha': str(i), 'actor': 'gh:1', 'at': iso(until - DAY*(1 + 7*i))}
                           for i in range(25)]
        data['messages'] = []
        temporal = analyze_temporal(data, parameters())
        for code in ('h1', 'h2'):
            temporal['authors']['gh:1'][code] = {'available': True, 'triggered': False,
                                                'reason': 'Condizione temporale esclusa', 'metrics': {}}
        row = classified(data, temporal)['gh:1']
        self.assertEqual(row['classification'], 'nessun_segnale_combinato')
        self.assertEqual(row['assessment_status'], 'determinate_with_incomplete_review_evidence')
        self.assertEqual(row['heuristics'], row['robust_heuristics'])
        self.assertFalse(row['review_data_uncertain'])

    def test_previous_masked_social_artifact_can_restore_observed_counts(self):
        data = other_owner_gap()
        social = analyze_social(data, parameters())
        criterion = {'available': False, 'triggered': None, 'reason': 'Dati ignoti',
                     'metrics': {'observed_available': True, 'observed_triggered': True,
                                 'observed_reason': 'Segnale osservato', 'missing_review_prs': [6357],
                                 'recent_commits': 6}}
        social['authors']['gh:1']['h5'] = criterion
        social['authors']['gh:1'].pop('observed_h5')
        row = classified(data, social=social)['gh:1']
        self.assertTrue(row['heuristics']['H5']['available'])
        self.assertTrue(row['heuristics']['H5']['triggered'])
        self.assertEqual(row['heuristics']['H5']['reason'], 'Segnale osservato')
        self.assertFalse(row['robust_heuristics']['H5']['available'])
        self.assertEqual(social['authors']['gh:1']['h5'], criterion)


class SocialObservedEvidenceTests(unittest.TestCase):
    def test_h5_observed_or_is_saved_before_unknown_outgoing_branch(self):
        data = dataset()
        add_pr(data, 6357, opened=20)
        data['commits'] = [{'actor': 'b', 'at': at(i)} for i in range(1, 7)]
        add_gap(data, 6357, at(20))
        social = analyze_social(data, {})['authors']['b']
        self.assertFalse(social['h5']['available'])
        self.assertTrue(social['observed_h5']['available'])
        self.assertTrue(social['observed_h5']['triggered'])
        self.assertEqual(social['observed_h5']['metrics']['outgoing_pr_communications'], 0)
        self.assertNotIn('missing_review_prs', social['observed_h5']['metrics'])
        self.assertNotIn('observed_available', social['observed_h5']['metrics'])

    def test_radio_and_overload_observed_values_remain_separate_from_uncertain_evidence(self):
        data = dataset()
        for number in (1, 2, 6357):
            add_pr(data, number, opened=200)
        # PR3 is mature in the 180-day radio-silence window, with observed
        # silence; the old PR also supplies the overload baseline and peak.
        data['pull_requests'][0]['created_at'] = at(100)
        data['pull_requests'][1]['created_at'] = at(100)
        data['pull_requests'][2]['created_at'] = at(100)
        for days in (90, 80, 70):
            add_comment(data, 6357, days)
        for days in range(31, 43):
            add_comment(data, 6357, days)
        data['commits'] = [{'actor': 'a', 'at': at(i)} for i in range(31, 41)]
        data['commits'].extend({'actor': 'a', 'at': at(i)} for i in range(1, 3))
        add_gap(data, 6357, at(100))
        social = analyze_social(data, {})['authors']['a']
        for code in ('h6', 'h7'):
            self.assertTrue(social['observed_' + code]['available'])
            self.assertTrue(social['observed_' + code]['triggered'])
            self.assertFalse(social[code]['available'])
            self.assertIsNone(social[code]['triggered'])
        social['h6']['metrics']['mature_prs'] = 999
        self.assertEqual(social['observed_h6']['metrics']['mature_prs'], 3)


if __name__ == '__main__':
    unittest.main()
