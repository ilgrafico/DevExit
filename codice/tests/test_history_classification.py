"""Ammissione permissiva e requisiti indipendenti delle euristiche."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ragequit.common import DAY, dt, iso
from ragequit.configuration import parameters
from ragequit.temporal import analyze_temporal
from ragequit.social import analyze_social
from ragequit.classification import classify_dataset
from test_pipeline import data_fixture


class HistoryClassificationTests(unittest.TestCase):
    def result(self, days):
        data = data_fixture()
        until = dt(data['meta']['observed_until'])
        data['commits'] = [c for c in data['commits'] if c['actor'] != 'gh:1']
        data['commits'].extend({'sha': f'history-{i}', 'actor': 'gh:1', 'at': iso(until-DAY*d)}
                               for i, d in enumerate(days))
        p = parameters()
        times = analyze_temporal(data, p)
        rows = classify_dataset(data, times, data['messages'], p, analyze_social(data, p))
        return next(r for r in rows if r['actor'] == 'gh:1')

    def test_five_distributed_days_admit_without_inventing_seasonality(self):
        row = self.result([120, 150, 180, 210, 240])
        self.assertTrue(row['cadence']['eligible'])
        self.assertNotEqual(row['classification'], 'storia_insufficiente')
        self.assertFalse(row['heuristics']['H1']['available'])
        self.assertFalse(row['heuristics']['H2']['available'])

    def test_old_history_is_not_lost_after_sparse_tail(self):
        row = self.result([200, 910, 940, 970, 1000])
        self.assertTrue(row['cadence']['eligible'])
        self.assertEqual(row['cadence']['baseline_source'], 'fullhistory')
        self.assertEqual(row['cadence']['recent_profile']['active_days'], 1)
        self.assertNotEqual(row['classification'], 'storia_insufficiente')
        # Il ritorno dopo una lunga pausa aumenta la soglia: non si presume una cadenza mensile.
        self.assertGreater(row['cadence']['absence_threshold'], 200)

    def test_insufficient_history_explains_exact_missing_requirement(self):
        row = self.result([200])
        self.assertEqual(row['classification'], 'storia_insufficiente')
        self.assertIn('1 giorni attivi', row['reasons'][0])
        self.assertIn('richiesti almeno 5', row['reasons'][0])
        self.assertIsNone(row['heuristic_compliance_percent'])


if __name__ == '__main__':
    unittest.main()
