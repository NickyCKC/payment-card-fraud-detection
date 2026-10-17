# SPDX-License-Identifier: GPL-3.0-only
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.artifact_bundle import FILES,export_bundle,restore_bundle
from scripts.decision_policy import digest,versions


class ArtifactBundleTests(unittest.TestCase):
    def make_root(self,root):
        for name,content in [(FILES[0],b'fake model bytes; never deserialized'),(FILES[1],b'{"synthetic":true}\n')]:
            path = root/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(content)
        (root/'configs').mkdir()
        (root/'docs').mkdir()
        policy = {'policy_version':1,'comparison':'>=','threshold':.5,'versions':versions(),
                  'files_sha256':{name:digest(root/name) for name in FILES[:2]}}
        (root/'configs/policy_v1.json').write_text(json.dumps(policy))
        recorded = {'policy_sha256':digest(root/'configs/policy_v1.json'),'metrics':{'tp':1}}
        result = root/FILES[3]
        result.parent.mkdir(parents=True,exist_ok=True)
        result.write_text(json.dumps(recorded))
        (root/'docs/final-results.json').write_text(json.dumps(recorded))
        (root/FILES[2]).write_text(json.dumps({'status':'complete','policy_sha256':recorded['policy_sha256'],
                                             'results_sha256':digest(result)}))

    def test_roundtrip_preserves_model_and_completed_assessment_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'source'
            root.mkdir()
            self.make_root(root)
            archive = Path(directory)/'bundle.zip'
            export_bundle(root,archive)
            restored = Path(directory)/'restored'
            (restored/'configs').mkdir(parents=True)
            (restored/'docs').mkdir()
            for name in ['configs/policy_v1.json','docs/final-results.json']:
                (restored/name).write_bytes((root/name).read_bytes())
            restore_bundle(restored,archive)
            restore_bundle(restored,archive)  # Identical existing files are safe.
            for name in FILES:
                self.assertEqual((restored/name).read_bytes(),(root/name).read_bytes())

    def test_changed_model_is_rejected_before_restoration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_root(root)
            archive = root/'valid.zip'
            export_bundle(root,archive)
            damaged = root/'damaged.zip'
            with zipfile.ZipFile(archive) as original,zipfile.ZipFile(damaged,'w') as output:
                for name in original.namelist():
                    content = b'changed' if name==FILES[0] else original.read(name)
                    output.writestr(name,content)
            with self.assertRaises(ValueError): restore_bundle(root,damaged)

    def test_unexpected_archive_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)/'bad.zip'
            with zipfile.ZipFile(archive,'w') as output:
                output.writestr('../outside.txt','invalid')
            with self.assertRaises(ValueError): restore_bundle(Path(directory),archive)

    def test_differing_existing_artifact_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_root(root)
            archive = root/'valid.zip'
            export_bundle(root,archive)
            (root/FILES[0]).write_bytes(b'existing different bytes')
            with self.assertRaises(FileExistsError): restore_bundle(root,archive)
            self.assertEqual((root/FILES[0]).read_bytes(),b'existing different bytes')


if __name__ == '__main__':
    unittest.main()
