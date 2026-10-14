# SPDX-License-Identifier: GPL-3.0-only
import unittest
import numpy as np
import pandas as pd
from scripts.prepare_data import validate_transactions

class DataValidationTests(unittest.TestCase):
    def setUp(self):
        self.valid = pd.DataFrame({
            'TRANSACTION_ID':[0,1], 'TX_DATETIME':['2026-01-01T00:01:00','2026-01-01T00:02:00'],
            'CUSTOMER_ID':[1,2], 'TERMINAL_ID':[0,1], 'TX_AMOUNT':[10.,20.],
            'TX_TIME_SECONDS':[60,120], 'TX_TIME_DAYS':[0,0],
            'TX_FRAUD':[0,1], 'TX_FRAUD_SCENARIO':[0,2]})
    def test_valid_records(self):
        validate_transactions(self.valid)
    def test_duplicate_identifiers(self):
        self.valid.loc[1,'TRANSACTION_ID']=0
        with self.assertRaises(ValueError): validate_transactions(self.valid)
    def test_missing_column(self):
        with self.assertRaises(ValueError): validate_transactions(self.valid.drop(columns=['TX_AMOUNT']))
    def test_invalid_timestamp(self):
        self.valid.loc[1,'TX_DATETIME']='invalid'
        with self.assertRaises(ValueError): validate_transactions(self.valid)
    def test_unordered_timestamps(self):
        with self.assertRaises(ValueError): validate_transactions(self.valid.iloc[::-1])
    def test_invalid_fraud_label(self):
        self.valid.loc[1,'TX_FRAUD']=2
        with self.assertRaises(ValueError): validate_transactions(self.valid)
    def test_nonfinite_amount(self):
        self.valid.loc[1,'TX_AMOUNT']=np.inf
        with self.assertRaises(ValueError): validate_transactions(self.valid)
    def test_inconsistent_elapsed_time(self):
        self.valid.loc[1,'TX_TIME_SECONDS']=100
        with self.assertRaises(ValueError): validate_transactions(self.valid)
    def test_mismatched_scenario(self):
        self.valid.loc[1,'TX_FRAUD_SCENARIO']=0
        with self.assertRaises(ValueError): validate_transactions(self.valid)

if __name__ == '__main__': unittest.main()
