"""H4 resta descrittiva; la classificazione richiede una finestra finale recente."""
from datetime import timedelta
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragequit.classification import classify_dataset
from ragequit.common import DAY, dt, iso
from ragequit.configuration import parameters
from ragequit.social import analyze_social
from ragequit.temporal import analyze_temporal


def classify_h4(last_window_age, *, inactive=True):
    """Una sequenza H4 positiva, con H3 disabilitata per isolare la decisione."""
    until = dt('2026-10-01T00:00:00Z')
    last_commit = until - DAY * (120 if inactive else 5)
    anchor = last_commit if inactive else until
    window_start = anchor - last_window_age
    values = [.1] * 3 + [.4] * 3 + [.8] * 3
    actors = {
        f'gh:{number}': {'id': f'gh:{number}', 'login': f'author{number}',
                         'identity': 'github_user_id', 'bot': False}
        for number in (1, 2)
    }
    commits = [{'sha': str(number), 'actor': 'gh:1',
                'at': iso(last_commit - DAY * (7 * number))}
               for number in range(25)]
    commits.append({'sha': 'active-project', 'actor': 'gh:2', 'at': iso(until - DAY)})
    messages = [
        {'id': f'review:{number}', 'actor': 'gh:1',
         'at': iso(window_start + DAY * (number - 6)), 'kind': 'review',
         'thread_number': 1, 'text': 'I strongly disagree with this awful decision.',
         'sentiment_status': 'ok', 'p_negative': value,
         'url': 'https://github.com/o/r/pull/1'}
        for number, value in enumerate(values)
    ]
    data = {'meta': {'repository': 'o/r', 'observed_until': iso(until),
                     'collected_at': iso(until), 'complete_in_declared_scope': True,
                     'repo_archived': False},
            'actors': actors, 'commits': commits, 'messages': messages,
            'pull_requests': [{'number': 1, 'actor': 'gh:1',
                               'created_at': iso(window_start - DAY * 10)}]}
    params = parameters({'final_negative_threshold': 1.0})
    temporal = analyze_temporal(data, params)
    if not inactive:
        # Isoliamo il contratto della classificazione: H1 è un segnale già calcolato.
        temporal['authors']['gh:1']['h1'].update(available=True, triggered=True)
    rows = classify_dataset(data, temporal, messages, params, analyze_social(data, params))
    row = next(row for row in rows if row['actor'] == 'gh:1')
    return row, window_start, window_start + DAY * 2


class TextRecencyTests(unittest.TestCase):
    def assert_raw_h4(self, row):
        self.assertTrue(row['heuristics']['H4']['available'])
        self.assertTrue(row['heuristics']['H4']['triggered'])
        self.assertFalse(row['heuristics']['H3']['triggered'])

    def test_old_deterioration_does_not_classify_later_abandonment(self):
        row, _, _ = classify_h4(DAY * 134)
        self.assert_raw_h4(row)
        self.assertEqual(row['heuristics']['H3']['metrics']['age_at_anchor_days'], 132)
        self.assertEqual(row['classification'], 'inattivo_causa_non_determinabile')
        self.assertFalse(row['requires_manual_review'])

    def test_recent_deterioration_can_support_abandonment(self):
        row, _, _ = classify_h4(DAY * 10)
        self.assert_raw_h4(row)
        self.assertEqual(row['classification'], 'candidato_abbandono_con_segnali_negativi')

    def test_entire_last_rolling_window_must_be_recent(self):
        row, _, _ = classify_h4(DAY * 31)
        self.assert_raw_h4(row)
        # L'ultimo messaggio ha 29 giorni, ma il primo della finestra ne ha 31.
        self.assertEqual(row['heuristics']['H3']['metrics']['age_at_anchor_days'], 29)
        self.assertEqual(row['classification'], 'inattivo_causa_non_determinabile')

    def test_exact_recency_boundary_is_included_and_exposed(self):
        row, start, latest = classify_h4(DAY * 30)
        self.assert_raw_h4(row)
        self.assertEqual(row['classification'], 'candidato_abbandono_con_segnali_negativi')
        metrics = row['heuristics']['H4']['metrics']
        self.assertEqual(metrics['last_window_start_at'], iso(start))
        self.assertEqual(metrics['last_window_age_days'], 30)
        self.assertEqual(metrics['latest_message_at'], iso(latest))

    def test_after_recency_boundary_is_excluded(self):
        row, _, _ = classify_h4(DAY * 30 + timedelta(seconds=1))
        self.assert_raw_h4(row)
        self.assertEqual(row['classification'], 'inattivo_causa_non_determinabile')

    def test_old_deterioration_does_not_signal_current_early_risk(self):
        row, _, _ = classify_h4(DAY * 60, inactive=False)
        self.assert_raw_h4(row)
        self.assertEqual(row['classification'], 'rallentamento_senza_evidenza_testuale')
        self.assertFalse(row['requires_manual_review'])

    def test_recent_deterioration_can_support_early_risk(self):
        row, _, _ = classify_h4(DAY * 10, inactive=False)
        self.assert_raw_h4(row)
        self.assertEqual(row['classification'], 'segnale_precoce_da_verificare')
        self.assertTrue(row['requires_manual_review'])


if __name__ == '__main__':
    unittest.main()
