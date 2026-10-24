"""Run repository checks; never perform the consumed final assessment."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json
from pathlib import Path
import re
import subprocess
import unittest

from scripts.decision_policy import ROOT,digest,verify_policy


def check_documents(root):
    paths = [root/'README.md',root/'THIRD_PARTY_NOTICES.md',*sorted((root/'docs').rglob('*.md'))]
    for path in paths:
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            if '://' in target or target.startswith('#'):
                continue
            local = target.split('#',1)[0].strip('<>')
            if local and not (path.parent/local).exists():
                raise ValueError(f'Missing local documentation link in {path.name}: {local}')
    return len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--portable',action='store_true',help='Run artifact-independent tests; exclude service integration')
    args = parser.parse_args()
    tracked = subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines()
    if any(name.split('/')[0] in {'data','models','reports','.venv'} for name in tracked):
        raise ValueError('Generated/private runtime artifacts must remain outside Git')
    provenance = json.loads((ROOT/'third_party/handbook/provenance.json').read_text())
    if digest(ROOT/'third_party/handbook/simulator.py')!=provenance['adapted_code_sha256']:
        raise ValueError('Pinned simulator source differs')
    print(f'Checked {check_documents(ROOT)} Markdown files and pinned source attribution.',flush=True)
    if not args.portable:
        verify_policy()
        print('Frozen artifacts verified. Running all tests with separate toy/demo fixtures.',flush=True)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for path in sorted((ROOT/'tests').glob('test_*.py')):
        if args.portable and path.name in {'test_service.py','test_ensemble_service.py'}:
            continue
        suite.addTests(loader.discover(str(ROOT/'tests'),pattern=path.name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print('Checks passed. Final-assessment command was not invoked.')


if __name__ == '__main__':
    main()
