"""Freshness checks reject old rows, invented clocks and unsupported input contracts."""
# SPDX-License-Identifier: GPL-3.0-only
import unittest
import pandas as pd
try:
    from scripts import assess_fresh_ensemble_data as subject
except ModuleNotFoundError:
    subject=None


@unittest.skipIf(subject is None,'Optional ensemble runtime not installed')
class FreshEnsembleDataTests(unittest.TestCase):
    def setUp(self):
        rows=[{c:0.0 for c in subject.scoring.INPUT_COLUMNS} for _ in range(2)]
        rows[0].update(Time=0,Class=0,V1=1.0)
        rows[1].update(Time=1,Class=1,V1=2.0)
        self.reference=pd.DataFrame(rows)
        self.fresh=self.reference.copy()
        self.fresh.Time+=100
        self.fresh.V1+=10
        self.provenance={'dataset_url':'https://example.org/new','pca_mapping_evidence_url':'https://example.org/mapping',
            'license':'test fixture only','same_original_pca_mapping':True,'compatible_original_time_origin':True,
            'independent_unseen_collection':True}

    def test_time_shifted_copy_is_not_fresh(self):
        old=self.reference.copy()
        old.Time+=100
        with self.assertRaisesRegex(ValueError,'overlap'):
            subject.check_dataset(old,self.reference,self.provenance)

    def test_missing_mapping_clock_and_labels_fail_closed(self):
        for frame,provenance in [(self.fresh.drop(columns='Time'),self.provenance),
                (self.fresh,{**self.provenance,'same_original_pca_mapping':False}),
                (self.reference,self.provenance),(self.fresh.assign(Class=0),self.provenance)]:
            with self.assertRaises(ValueError):
                subject.check_dataset(frame,self.reference,provenance)

    def test_structurally_valid_toy_data_does_not_certify_external_provenance(self):
        checks=subject.check_dataset(self.fresh,self.reference,self.provenance)
        self.assertEqual(checks['rows'],2)
        self.assertFalse(checks['provenance_claims_machine_verified'])
