"""Review irrecuperabili: esiti osservati e verifica conservativa distinti.

Solo dataset sintetici locali; non legge né modifica gli esperimenti reali.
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
from ragequit.coverage import review_gaps, intersecting_gaps
from ragequit.social import analyze_social
from ragequit.temporal import analyze_temporal
from test_pipeline import data_fixture
from test_social_report import dataset, add_pr, add_comment, at


def add_gap(data, number, created_at):
    until = data['meta']['observed_until']
    data['meta'].update(complete_in_declared_scope=False,
                        complete_except_missing_reviews=True,
                        review_gaps=[{'pr_number': number, 'http_status': 404,
                                      'unknown_reviewers': True,
                                      'possible_start': created_at,
                                      'possible_end': until,
                                      'endpoint': f'/repos/owner/project/pulls/{number}/reviews',
                                      'page': 1}])


def classify(data, temporal=None):
    p = parameters()
    temporal = temporal or analyze_temporal(data, p)
    rows = classify_dataset(data, temporal, data['messages'], p, analyze_social(data, p))
    return {row['actor']: row for row in rows}


def other_owner_gap(days=200):
    data = data_fixture()
    start = iso(dt(data['meta']['observed_until']) - DAY * days)
    data['pull_requests'].append({'number': 6357, 'actor': 'gh:2',
                                  'created_at': start,
                                  'closed_at': iso(dt(data['meta']['observed_until']) - DAY * (days - 1)),
                                  'merged_at': None})
    add_gap(data, 6357, start)
    return data


class ClassificationGapTests(unittest.TestCase):
    def test_missing_review_of_another_owners_pr_can_change_absence(self):
        data = other_owner_gap()
        times = analyze_temporal(data, parameters())['authors']['gh:1']
        self.assertTrue(times['inactive_from_observed_data'])
        self.assertFalse(times['activity_absence_determinable'])
        self.assertEqual(times['activity_gap_bounds_days'], {'minimum': 0.0, 'maximum': 120.0})
        row = classify(data)['gh:1']
        self.assertEqual(row['observed_classification'], 'candidato_abbandono_con_segnali_negativi')
        self.assertEqual(row['classification'], 'candidato_abbandono_con_segnali_negativi')
        self.assertEqual(row['robust_classification'], 'non_valutabile_review_mancanti')
        self.assertEqual(row['assessment_status'], 'provisional_incomplete_reviews')
        self.assertTrue(row['review_data_uncertain'])
        self.assertIsNotNone(row['heuristic_compliance_percent'])
        self.assertIsNone(row['robust_score_percent'])
        self.assertIsNone(row['paper_inspired_proxy'])
        self.assertEqual(row['missing_review_prs'], [6357])

    def test_last_text_and_trend_are_unknown_for_other_possible_reviewers(self):
        data = other_owner_gap()
        base = data['messages'][0]
        until = dt(data['meta']['observed_until'])
        data['messages'] = [dict(base, id=f'review:{i}', at=iso(until-DAY*(128-i)),
                                 p_negative=(.1, .4, .8)[i//3]) for i in range(9)]
        row = classify(data)['gh:1']
        for code in ('H3', 'H4'):
            criterion = row['robust_heuristics'][code]
            self.assertFalse(criterion['available'])
            self.assertIsNone(criterion['triggered'])
            self.assertTrue(criterion['metrics']['observed_available'])
            self.assertTrue(criterion['metrics']['observed_triggered'])
            self.assertEqual(criterion['metrics']['missing_review_prs'], [6357])
            self.assertTrue(row['heuristics'][code]['available'])
            self.assertTrue(row['heuristics'][code]['triggered'])
        self.assertTrue(row['evidence'])

    def test_gap_after_observed_last_activity_can_move_last_text_anchor(self):
        data = other_owner_gap(days=20)
        row = classify(data)['gh:1']
        self.assertFalse(row['robust_heuristics']['H3']['available'])
        self.assertIsNone(row['robust_heuristics']['H3']['triggered'])
        self.assertTrue(row['heuristics']['H3']['available'])
        self.assertTrue(row['heuristics']['H3']['triggered'])
        self.assertEqual(row['classification'], 'candidato_abbandono_con_segnali_negativi')
        self.assertEqual(row['robust_classification'], 'non_valutabile_review_mancanti')
        self.assertEqual(row['assessment_status'], 'provisional_incomplete_reviews')

    def test_commit_only_measures_unchanged_by_missing_reviews(self):
        complete = data_fixture()
        partial = deepcopy(complete)
        add_gap(partial, 1, partial['pull_requests'][0]['created_at'])
        p = parameters()
        before = analyze_temporal(complete, p)
        after = analyze_temporal(partial, p)
        for key in before['authors']:
            for field in ('h1', 'h2', 'cadence', 'commits', 'first_commit',
                          'last_commit', 'commit_gap_days', 'slowed',
                          'observed_returns_after_long_gap'):
                self.assertEqual(before['authors'][key].get(field), after['authors'][key].get(field))
        self.assertEqual(before['identity_coverage'], after['identity_coverage'])

    def test_recent_observed_activity_definitely_rules_out_absence(self):
        data = other_owner_gap()
        data['commits'].append({'sha': 'recent', 'actor': 'gh:1',
                                'at': iso(dt(data['meta']['observed_until']) - DAY)})
        result = analyze_temporal(data, parameters())['authors']['gh:1']
        self.assertFalse(result['inactive'])
        self.assertTrue(result['activity_absence_determinable'])
        self.assertEqual(result['activity_gap_bounds_days'], {'minimum': 0.0, 'maximum': 1.0})

    def test_recent_project_commit_definitely_rules_out_project_dormancy(self):
        data = other_owner_gap()
        result = analyze_temporal(data, parameters())
        self.assertFalse(result['project_dormant'])
        self.assertTrue(result['project_dormancy_determinable'])

    def test_early_temporal_signal_without_observed_text_cannot_certify_negative_result(self):
        data = other_owner_gap()
        until = dt(data['meta']['observed_until'])
        data['commits'] = [{'sha': str(i), 'actor': 'gh:1', 'at': iso(until-DAY*(1+7*i))}
                           for i in range(25)]
        data['messages'] = []
        times = analyze_temporal(data, parameters())
        times['authors']['gh:1']['h1'] = {'available': True, 'triggered': True,
                                        'reason': 'Anomalia temporale sintetica', 'metrics': {}}
        row = classify(data, times)['gh:1']
        self.assertEqual(row['observed_classification'], 'rallentamento_senza_evidenza_testuale')
        self.assertEqual(row['classification'], 'rallentamento_senza_evidenza_testuale')
        self.assertEqual(row['robust_classification'], 'non_valutabile_review_mancanti')
        self.assertEqual(row['heuristic_compliance_percent'], 100.0)
        # H1 sintetica e H5 osservata sono entrambe attive; H3/H4 restano
        # indisponibili per mancanza di testi, senza inventare negatività.
        self.assertEqual(row['heuristic_active_count'], 2)
        self.assertEqual(row['heuristic_available_count'], 2)
        self.assertTrue(row['heuristics']['H5']['triggered'])
        self.assertFalse(row['heuristics']['H3']['available'])
        self.assertFalse(row['heuristics']['H4']['available'])
        self.assertIsNone(row['robust_score_percent'])
        self.assertEqual(row['assessment_status'], 'provisional_incomplete_reviews')

    def test_category_can_remain_stable_when_commit_conditions_rule_out_combination(self):
        data = other_owner_gap()
        until = dt(data['meta']['observed_until'])
        data['commits'] = [{'sha': str(i), 'actor': 'gh:1', 'at': iso(until-DAY*(1+7*i))}
                           for i in range(25)]
        data['messages'] = []
        times = analyze_temporal(data, parameters())
        for code in ('h1', 'h2'):
            times['authors']['gh:1'][code] = {'available': True, 'triggered': False,
                                             'reason': 'Condizione temporale non soddisfatta', 'metrics': {}}
        row = classify(data, times)['gh:1']
        self.assertEqual(row['classification'], 'nessun_segnale_combinato')
        self.assertFalse(row['review_data_uncertain'])
        self.assertTrue(row['review_evidence_incomplete'])
        self.assertEqual(row['robust_classification'], 'nessun_segnale_combinato')
        self.assertEqual(row['assessment_status'], 'determinate_with_incomplete_review_evidence')
        self.assertFalse(row['robust_heuristics']['H3']['available'])
        self.assertFalse(row['robust_heuristics']['H4']['available'])

    def test_non_review_partial_collection_remains_non_evaluable(self):
        data = other_owner_gap()
        data['meta']['complete_except_missing_reviews'] = False
        row = classify(data)['gh:1']
        self.assertEqual(row['classification'], 'non_valutabile_raccolta_parziale')
        self.assertEqual(row['robust_classification'], 'non_valutabile_raccolta_parziale')
        self.assertEqual(row['assessment_status'], 'not_evaluable')
        self.assertIsNone(row['heuristic_compliance_percent'])


class SocialGapTests(unittest.TestCase):
    def test_zero_observed_outgoing_is_not_certain_lone_wolf_for_unknown_reviewers(self):
        data = dataset()
        add_pr(data, 6357, opened=20)
        data['commits'] = [{'actor': 'b', 'at': at(i)} for i in range(1, 7)]
        add_gap(data, 6357, at(20))
        social = analyze_social(data, {})['authors']['b']
        h5 = social['h5']
        self.assertEqual(h5['metrics']['outgoing_pr_communications'], 0)
        self.assertFalse(h5['available'])
        self.assertIsNone(h5['triggered'])
        self.assertTrue(h5['metrics']['observed_triggered'])
        self.assertTrue(social['observed_h5']['available'])
        self.assertTrue(social['observed_h5']['triggered'])
        self.assertNotIn('missing_review_prs', social['observed_h5']['metrics'])

    def test_missing_own_review_does_not_prove_radio_silence(self):
        data = dataset()
        for number in (1, 2, 6357):
            add_pr(data, number, opened=20)
        add_gap(data, 6357, at(20))
        social = analyze_social(data, {})['authors']['a']
        h6 = social['h6']
        self.assertTrue(h6['metrics']['observed_triggered'])
        self.assertFalse(h6['available'])
        self.assertIsNone(h6['triggered'])
        self.assertTrue(social['observed_h6']['available'])
        self.assertTrue(social['observed_h6']['triggered'])
        self.assertNotIn('missing_review_prs', social['observed_h6']['metrics'])

    def test_h6_incoming_uncertainty_can_be_scoped_to_known_owner(self):
        data = dataset()
        add_pr(data, 6357, opened=20)
        for number in (10, 11, 12):
            add_pr(data, number, opened=20, actor='b')
        add_gap(data, 6357, at(20))
        result = analyze_social(data, {})['authors']
        self.assertFalse(result['a']['h6']['available'])
        self.assertTrue(result['b']['h6']['available'])
        self.assertTrue(result['b']['h6']['triggered'])

    def test_closed_pr_does_not_bound_review_times_or_protect_overload_ratio(self):
        data = dataset()
        add_pr(data, 6357, opened=300, closed_at=at(290))
        for days in (200, 150, 100):
            add_comment(data, 6357, days)
        for days in range(31, 43):
            add_comment(data, 6357, days)
        data['commits'] = [{'actor': 'a', 'at': at(i)} for i in range(31, 41)]
        data['commits'].extend({'actor': 'a', 'at': at(i)} for i in range(1, 3))
        add_gap(data, 6357, at(300))
        social = analyze_social(data, {})['authors']['a']
        h7 = social['h7']
        self.assertFalse(h7['available'])
        self.assertIsNone(h7['triggered'])
        self.assertTrue(h7['metrics']['observed_triggered'])
        self.assertEqual(h7['metrics']['missing_review_prs'], [6357])
        self.assertTrue(social['observed_h7']['available'])
        self.assertTrue(social['observed_h7']['triggered'])
        self.assertNotIn('missing_review_prs', social['observed_h7']['metrics'])

    def test_h7_gap_opened_after_peak_cannot_change_earlier_incoming_counts(self):
        data = dataset()
        add_pr(data, 1, opened=300)
        for days in (200, 150, 100):
            add_comment(data, 1, days)
        for days in range(31, 43):
            add_comment(data, 1, days)
        data['commits'] = [{'actor': 'a', 'at': at(i)} for i in range(31, 41)]
        data['commits'].extend({'actor': 'a', 'at': at(i)} for i in range(1, 3))
        add_pr(data, 6357, opened=20)
        add_gap(data, 6357, at(20))
        h7 = analyze_social(data, {})['authors']['a']['h7']
        self.assertTrue(h7['available'])
        self.assertTrue(h7['triggered'])

    def test_h5_certain_or_branch_preserved_when_other_branch_missing(self):
        data = dataset()
        for number in (1, 2, 3):
            add_pr(data, number, opened=20)
        add_pr(data, 6357, opened=20, actor='b')
        data['commits'] = [{'actor': 'a', 'at': at(i)} for i in range(1, 7)]
        add_gap(data, 6357, at(20))
        social = analyze_social(data, {})['authors']['a']
        h5 = social['h5']
        self.assertTrue(h5['available'])
        self.assertTrue(h5['triggered'])
        self.assertTrue(h5['metrics']['isolated_prs_determinable'])
        self.assertIn('certo', h5['reason'])
        self.assertTrue(social['observed_h5']['triggered'])
        self.assertNotIn('missing_review_prs', social['observed_h5']['metrics'])
        self.assertNotIn('isolated_prs_determinable', social['observed_h5']['metrics'])


class GapContractTests(unittest.TestCase):
    def test_malformed_gap_metadata_rejected_instead_of_silently_complete(self):
        data = other_owner_gap()
        valid_gap = deepcopy(data['meta']['review_gaps'][0])
        malformed = ({}, None, '', {'pr_number': 6357},
                     [dict(valid_gap, unknown_reviewers=False)],
                     [dict(valid_gap, http_status=403)],
                     [dict(valid_gap, pr_number=True)],
                     [dict(valid_gap, pr_number=-1)],
                     [dict(valid_gap, possible_start=None)],
                     [dict(valid_gap, possible_end='2026-10-02T00:00:00Z')],
                     [dict(valid_gap, possible_start='2026-10-02T00:00:00Z')],
                     [{k: v for k, v in valid_gap.items() if k != 'possible_start'}])
        for bad in malformed:
            with self.subTest(gaps=bad):
                invalid = deepcopy(data)
                invalid['meta']['review_gaps'] = bad
                with self.assertRaises(ValueError):
                    review_gaps(invalid)

    def test_gaps_cannot_be_declared_complete(self):
        data = other_owner_gap()
        data['meta']['complete_in_declared_scope'] = True
        with self.assertRaises(ValueError):
            review_gaps(data)

    def test_interval_boundary_before_creation_cannot_include_missing_review(self):
        data = other_owner_gap(days=20)
        gaps = review_gaps(data)
        until = dt(data['meta']['observed_until'])
        self.assertFalse(intersecting_gaps(gaps, until-DAY*200, until-DAY*21))
        self.assertTrue(intersecting_gaps(gaps, until-DAY*200, until-DAY*20))


if __name__ == '__main__':
    unittest.main()
