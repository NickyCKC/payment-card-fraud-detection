# SPDX-License-Identifier: GPL-3.0-only
import unittest
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from scripts.history_features import HistoryState, replay_features, reference_features
from scripts.run_history_experiments import development_replay


class HistoryTests(unittest.TestCase):
    def frame(self):
        times = ['2026-01-01', '2026-01-01', '2026-01-02', '2026-01-08',
                 '2026-01-08 00:00:01', '2026-01-09', '2026-01-22',
                 '2026-01-22 00:00:01', '2026-01-30']
        return pd.DataFrame({'TRANSACTION_ID':range(len(times)),
            'TX_DATETIME':pd.to_datetime(times, format='mixed'),
            'CUSTOMER_ID':[0,0,0,0,1,1,0,0,9], 'TERMINAL_ID':[0,0,0,0,0,0,0,0,9],
            'TX_AMOUNT':[10.,30.,20.,60.,80.,40.,90.,70.,10.],
            'TX_FRAUD':[1,0,0,1,0,0,0,0,0]})

    def test_replay_matches_independent_scan_at_window_and_delay_boundaries(self):
        frame = self.frame()
        actual = replay_features(frame)
        for _,row in frame.iterrows():
            np.testing.assert_allclose(actual.loc[row.TRANSACTION_ID], reference_features(frame,row), atol=1e-12)

    def test_randomized_history_matches_reference(self):
        rng = np.random.default_rng(42)
        seconds = np.sort(rng.integers(0,30*86400,100))
        frame = pd.DataFrame({'TRANSACTION_ID':range(100),
            'TX_DATETIME':pd.Timestamp('2026-01-01')+pd.to_timedelta(seconds,unit='s'),
            'CUSTOMER_ID':rng.integers(0,4,100), 'TERMINAL_ID':rng.integers(0,3,100),
            'TX_AMOUNT':rng.uniform(0,500,100), 'TX_FRAUD':rng.integers(0,2,100)})
        result = replay_features(frame)
        for _,row in frame.iterrows():
            np.testing.assert_allclose(result.loc[row.TRANSACTION_ID], reference_features(frame,row), atol=1e-10)

    def test_incremental_groups_match_offline_replay(self):
        frame = self.frame()
        state = HistoryState()
        online = pd.concat([state.process_group(g) for _,g in frame.groupby('TX_DATETIME',sort=False)])
        pd.testing.assert_frame_equal(online,replay_features(frame))

    def test_simultaneous_payments_cannot_see_each_other(self):
        result = replay_features(self.frame())
        self.assertEqual(result.loc[0,'customer_count_7d'],0)
        self.assertEqual(result.loc[1,'customer_count_7d'],0)
        self.assertEqual(result.loc[2,'customer_count_1d'],2)
        self.assertEqual(result.loc[2,'customer_mean_7d'],20.)

    def test_label_arrival_exactly_at_decision_is_excluded(self):
        result = replay_features(self.frame())
        self.assertEqual(result.loc[3,'terminal_known_count_14d'],0)
        self.assertEqual(result.loc[4,'terminal_known_count_14d'],2)
        self.assertEqual(result.loc[4,'terminal_known_fraud_rate_14d'],.5)

    def test_future_labels_cannot_change_earlier_features(self):
        frame = self.frame()
        before = replay_features(frame)
        frame.loc[frame['TX_DATETIME'] >= pd.Timestamp('2026-01-08'),'TX_FRAUD'] ^= 1
        after = replay_features(frame)
        pd.testing.assert_frame_equal(before.loc[:5],after.loc[:5])

    def test_prefix_is_independent_of_future_transactions(self):
        frame = self.frame()
        pd.testing.assert_frame_equal(replay_features(frame).loc[:5],replay_features(frame.iloc[:6]))

    def test_unknown_entities_have_explicit_missing_history_flags(self):
        row = replay_features(self.frame()).loc[8]
        self.assertEqual(row['customer_no_history_7d'],1)
        self.assertEqual(row['terminal_no_label_history_14d'],1)
        self.assertEqual(row['customer_amount_ratio_7d'],0)
        self.assertEqual(row['customer_gap_hours'],168)

    def test_reversed_group_and_duplicate_replay_are_rejected(self):
        frame = self.frame()
        with self.assertRaises(ValueError): replay_features(frame.iloc[::-1])
        state = HistoryState()
        state.process_group(frame.iloc[:2])
        with self.assertRaises(ValueError): state.process_group(frame.iloc[:2])
        later = frame.iloc[2:3].copy()
        later['TRANSACTION_ID'] = 0
        with self.assertRaises(ValueError): state.process_group(later)

    def test_scenario_column_has_no_effect(self):
        frame = self.frame()
        expected = replay_features(frame)
        frame['TX_FRAUD_SCENARIO'] = 'forbidden'
        pd.testing.assert_frame_equal(expected,replay_features(frame))

    def test_pending_period_contributes_observations_but_not_early_labels(self):
        dates = pd.to_datetime(['2026-01-23','2026-01-30','2026-01-31','2026-02-07'])
        frame = pd.DataFrame({'TRANSACTION_ID':range(4),'TX_DATETIME':dates,
            'CUSTOMER_ID':[0]*4,'TERMINAL_ID':[0]*4,'TX_AMOUNT':[10.,20.,30.,40.],
            'TX_FRAUD':[0,1,0,0]})
        result = replay_features(frame)
        self.assertEqual(result.loc[2,'customer_count_7d'],1)
        self.assertEqual(result.loc[2,'terminal_known_fraud_rate_14d'],0)
        self.assertEqual(result.loc[3,'terminal_known_fraud_rate_14d'],.5)

    def test_pending_loader_checks_eligibility_even_with_matching_hash(self):
        frame = self.frame().iloc[2:3].copy()
        protocol = {'start':'2026-01-01','fit_at':'2026-01-31','label_delay_days':7}
        frame['TX_DATETIME'] = '2026-01-30'
        frame['LABEL_AVAILABLE_AT'] = '2026-02-06'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'pending_before_fit.csv'
            def manifest():
                frame.to_csv(path,index=False)
                return {'partitions':{'pending_before_fit':{
                    'rows':len(frame),'csv_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}}}
            empty = frame.iloc[:0]
            result = development_replay(Path(folder),protocol,empty,empty,manifest())
            self.assertEqual(len(result),1)
            frame['LABEL_AVAILABLE_AT'] = '2026-01-31'
            with self.assertRaises(ValueError):
                development_replay(Path(folder),protocol,empty,empty,manifest())


if __name__ == '__main__':
    unittest.main()
