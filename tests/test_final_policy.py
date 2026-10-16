# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.decision_policy import claim_assessment, decisions, digest, verify_policy, versions
from scripts.evaluate_final import read_assessment_timeline


class PolicyTests(unittest.TestCase):
    def test_threshold_boundary_maps_to_review(self):
        threshold = .8649648578340251
        score = [np.nextafter(threshold,0),threshold,np.nextafter(threshold,1)]
        self.assertEqual(decisions(score,threshold).tolist(),['approve','review','review'])

    def test_invalid_scores_and_threshold_rejected(self):
        for scores in [[np.nan],[np.inf],[-.1],[1.1],[[.5]]]:
            with self.assertRaises(ValueError): decisions(scores,.5)
        for threshold in [np.nan,np.inf,-.1,1.1]:
            with self.assertRaises(ValueError): decisions([.5],threshold)

    def test_assessment_marker_blocks_second_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'attempt.json'
            claim_assessment(path,'frozen-hash')
            original = path.read_bytes()
            with self.assertRaises(FileExistsError): claim_assessment(path,'another-hash')
            self.assertEqual(path.read_bytes(),original)

    def test_frozen_file_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'configs').mkdir()
            artifact = root/'model.joblib'
            artifact.write_bytes(b'test artifact; not loaded')
            policy = {'policy_version':1,'comparison':'>=','versions':versions(),'threshold':.5,
                      'files_sha256':{'model.joblib':digest(artifact)}}
            (root/'configs/policy_v1.json').write_text(json.dumps(policy))
            self.assertEqual(verify_policy(root)['threshold'],.5)
            artifact.write_bytes(b'changed')
            with self.assertRaises(ValueError): verify_policy(root)

    def test_text_hash_handles_git_line_endings_without_ignoring_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'source.py'
            path.write_bytes(b'first\nsecond\n')
            expected = digest(path)
            path.write_bytes(b'first\r\nsecond\r\n')
            self.assertEqual(digest(path),expected)
            path.write_bytes(b'changed\nsecond\n')
            self.assertNotEqual(digest(path),expected)

    def test_full_replay_includes_wait_and_preserves_final_partition(self):
        protocol = {'start':'2026-01-01','fit_at':'2026-01-31','validation_end':'2026-02-15',
                    'test_start':'2026-02-22','end':'2026-03-02','label_delay_days':7}
        dates = {'train':['2026-01-01','2026-01-02'],
                 'pending_before_fit':['2026-01-30'],
                 'validation':['2026-01-31','2026-02-01'],
                 'label_wait':['2026-02-16'], 'test':['2026-02-22','2026-02-23']}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root/'data/splits'
            folder.mkdir(parents=True)
            manifest = {'protocol':protocol,'partitions':{}}
            identifier = 0
            for name,days in dates.items():
                n = len(days)
                frame = pd.DataFrame({'TRANSACTION_ID':range(identifier,identifier+n),
                    'TX_DATETIME':days,'CUSTOMER_ID':[0]*n,'TERMINAL_ID':[0]*n,
                    'TX_AMOUNT':[10.]*n,'TX_FRAUD':list(range(n)),
                    'LABEL_AVAILABLE_AT':pd.to_datetime(days)+pd.Timedelta(days=7)})
                identifier += n
                path = folder/f'{name}.csv'
                frame.to_csv(path,index=False)
                manifest['partitions'][name] = {'rows':n,'frauds':int(frame['TX_FRAUD'].sum()),'csv_sha256':digest(path)}
            (folder/'manifest.json').write_text(json.dumps(manifest))
            timeline,test,_ = read_assessment_timeline(root,protocol)
            self.assertEqual(len(timeline),8)
            self.assertEqual(test['TRANSACTION_ID'].tolist(),[6,7])
            self.assertIn('2026-02-16',timeline['TX_DATETIME'].tolist())
            with (folder/'test.csv').open('a') as output: output.write('\n')
            with self.assertRaises(ValueError): read_assessment_timeline(root,protocol)


if __name__ == '__main__':
    unittest.main()
