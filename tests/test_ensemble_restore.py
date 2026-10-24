"""Restoration rejects incorrect archives before creating files or loading models."""
# SPDX-License-Identifier: GPL-3.0-only
import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile
try:
    from scripts.restore_ensemble_bundle import restore
except ModuleNotFoundError:
    restore=None


@unittest.skipIf(restore is None,'Optional ensemble runtime not installed')
class EnsembleRestoreTests(unittest.TestCase):
    def test_wrong_checksum_does_not_restore_any_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);bundle=root/'test.zip'
            with zipfile.ZipFile(bundle,'w') as archive:
                archive.writestr('hello.txt','test')
            with self.assertRaisesRegex(ValueError,'checksum'):
                restore(bundle,root/'destination','0'*64)
            self.assertFalse((root/'destination').exists())

    def test_zip_traversal_is_rejected_even_with_matching_archive_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);bundle=root/'test.zip'
            with zipfile.ZipFile(bundle,'w') as archive:
                archive.writestr('../outside.txt','test')
            with self.assertRaisesRegex(ValueError,'unsafe'):
                restore(bundle,root/'destination',hashlib.sha256(bundle.read_bytes()).hexdigest())
            self.assertFalse((root/'outside.txt').exists())
