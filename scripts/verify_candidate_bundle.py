"""Restore the retained bundle in a checked temporary directory and score in a fresh process."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from scripts import original_card_candidate as scoring

ROOT = scoring.ROOT


def main():
    evidence = json.loads((ROOT / 'docs/retained-candidate-results.json').read_text(encoding='utf-8'))
    bundle = ROOT / evidence['bundle_path']
    if scoring.digest(bundle) != evidence['bundle_sha256']:
        raise ValueError('Retained archive changed')
    example = ROOT / 'examples/original_card_payment.json'
    payload = json.loads(example.read_text(encoding='utf-8'))
    expected = scoring.load_candidate().score(payload)
    parent = (ROOT / 'reports').resolve()
    with tempfile.TemporaryDirectory(prefix='candidate-restore-', dir=parent) as directory:
        restored = Path(directory).resolve()
        if not restored.is_relative_to(parent):
            raise ValueError('Temporary restoration directory escaped reports')
        with zipfile.ZipFile(bundle) as archive:
            for member in archive.namelist():
                if not (restored / member).resolve().is_relative_to(restored):
                    raise ValueError('Archive member escaped restoration directory')
            archive.extractall(restored)
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        command = """from pathlib import Path
from scripts import original_card_candidate as candidate
from scripts import time_representation
assert Path(candidate.__file__).resolve().is_relative_to(Path.cwd().resolve())
assert Path(time_representation.__file__).resolve().is_relative_to(Path.cwd().resolve())
candidate.main()
"""
        completed = subprocess.run([sys.executable, '-c', command, '--input', str(example)],
            cwd=restored, env=environment, capture_output=True, text=True, check=True)
        if json.loads(completed.stdout) != expected:
            raise ValueError('Restored standalone CLI changed scoring output')
    result = {'bundle_sha256': evidence['bundle_sha256'], 'fresh_process_exit_code': completed.returncode,
        'isolated_bundle_directory': True, 'source_checkout_not_on_PYTHONPATH': True,
        'scorer_and_transformer_imported_from_restored_bundle': True,
        'same_score_threshold_and_review_flag': True, 'input': 'Artificial example features; not a real dataset row',
        'source_code_sha256': scoring.digest(ROOT / 'scripts/verify_candidate_bundle.py')}
    (ROOT / 'docs/candidate-restoration-results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
