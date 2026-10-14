# SPDX-License-Identifier: GPL-3.0-only
import unittest
import pandas as pd
from scripts.prepare_splits import split_transactions, history_before, validate_protocol


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.config = {'start':'2026-01-01', 'fit_at':'2026-01-31',
                       'validation_end':'2026-02-15', 'test_start':'2026-02-22',
                       'end':'2026-03-02', 'label_delay_days':7}
        dates = ['2026-01-01', '2026-01-02', '2026-01-24', '2026-01-24 00:00:01',
                 '2026-01-31', '2026-02-01', '2026-02-15', '2026-02-22', '2026-02-23']
        self.frame = pd.DataFrame({
            'TRANSACTION_ID':range(9), 'TX_DATETIME':pd.to_datetime(dates, format='mixed'),
            'TX_FRAUD':[0,1,0,1,0,1,0,0,1], 'TX_FRAUD_SCENARIO':[0,2,0,3,0,2,0,0,2],
            'CUSTOMER_ID':[0]*9, 'TERMINAL_ID':[1]*9, 'TX_AMOUNT':[10.]*9})

    def test_boundary_membership_and_complete_partition(self):
        parts = split_transactions(self.frame, self.config)
        self.assertEqual(parts['train']['TRANSACTION_ID'].tolist(), [0,1,2])
        self.assertEqual(parts['pending_before_fit']['TRANSACTION_ID'].tolist(), [3])
        self.assertEqual(parts['validation']['TRANSACTION_ID'].tolist(), [4,5])
        self.assertEqual(parts['label_wait']['TRANSACTION_ID'].tolist(), [6])
        self.assertEqual(parts['test']['TRANSACTION_ID'].tolist(), [7,8])
        self.assertEqual(sum(map(len, parts.values())), len(self.frame))
        self.assertTrue(all('TX_FRAUD_SCENARIO' not in part for part in parts.values()))

    def test_current_future_and_immature_labels_excluded(self):
        observations, labels = history_before(self.frame, '2026-01-31', 7)
        self.assertEqual(observations['TRANSACTION_ID'].tolist(), [0,1,2,3])
        self.assertEqual(labels['TRANSACTION_ID'].tolist(), [0,1])
        self.assertNotIn('TX_FRAUD', observations)
        self.assertNotIn('TX_FRAUD_SCENARIO', observations)

    def test_simultaneous_transactions_excluded(self):
        frame = self.frame.copy()
        frame.loc[1,'TX_DATETIME'] = frame.loc[0,'TX_DATETIME']
        observations, labels = history_before(frame, '2026-01-01', 0)
        self.assertTrue(observations.empty)
        self.assertTrue(labels.empty)

    def test_validation_labels_need_waiting_period(self):
        self.config['test_start'] = '2026-02-21'
        with self.assertRaises(ValueError): validate_protocol(self.config)

    def test_training_labels_must_have_time_to_mature(self):
        self.config['label_delay_days'] = 31
        with self.assertRaises(ValueError): validate_protocol(self.config)

    def test_out_of_period_data_rejected(self):
        self.frame.loc[8,'TX_DATETIME'] = pd.Timestamp('2026-03-02')
        with self.assertRaises(ValueError): split_transactions(self.frame, self.config)

    def test_duplicate_ids_rejected(self):
        self.frame.loc[1,'TRANSACTION_ID'] = 0
        with self.assertRaises(ValueError): split_transactions(self.frame, self.config)

    def test_single_class_partition_rejected(self):
        self.frame.loc[8,'TX_FRAUD'] = 0
        with self.assertRaises(ValueError): split_transactions(self.frame, self.config)


if __name__ == '__main__':
    unittest.main()
