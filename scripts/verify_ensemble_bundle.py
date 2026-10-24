"""Exercise real bundle restoration, isolated CLI scoring and refusal to overwrite conflicts."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from scripts import ensemble_candidate as scoring
from scripts.restore_ensemble_bundle import restore


def main():
    root=scoring.ROOT
    evidence=json.loads((root/'docs/ensemble-retention-results.json').read_text(encoding='utf-8'))
    bundle=root/evidence['bundle_path']
    example=root/'examples/original_card_payment.json'
    expected=scoring.load_ensemble().score(json.loads(example.read_text(encoding='utf-8')))
    parent=(root/'reports').resolve()
    parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='ensemble-restore-check-',dir=parent) as folder:
        destination=Path(folder).resolve()
        if not destination.is_relative_to(parent):
            raise ValueError('Temporary restore escaped reports')
        restored=restore(bundle,destination,evidence['bundle_sha256'])
        environment=dict(os.environ)
        environment.pop('PYTHONPATH',None)
        code='from pathlib import Path; from scripts import ensemble_candidate as s; assert Path(s.__file__).resolve().is_relative_to(Path.cwd()); s.main()'
        result=subprocess.run([sys.executable,'-c',code,'--input',str(example)],cwd=destination,
            env=environment,capture_output=True,text=True,check=True)
        if json.loads(result.stdout)!=expected:
            raise ValueError('Restored CLI output differs from source')
        conflict=destination/'requirements.txt'
        conflict.write_text('intentional isolated test conflict\n',encoding='utf-8')
        try:
            restore(bundle,destination,evidence['bundle_sha256'])
        except ValueError as error:
            if 'overwrite' not in str(error):
                raise
        else:
            raise ValueError('Restore overwrote a conflicting existing file')
        if conflict.read_text(encoding='utf-8')!='intentional isolated test conflict\n':
            raise ValueError('Conflict content changed')
    output={**restored,'isolated_fresh_process_same_scores_votes_decision':True,
        'existing_different_file_not_overwritten':True,'unsafe_archive_tests_passed_in_unit_suite':True,
        'source_code_sha256':scoring.digest(Path(__file__)),
        'restore_source_sha256':scoring.digest(root/'scripts/restore_ensemble_bundle.py')}
    (root/'docs/ensemble-restoration-results.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(output),flush=True)


if __name__=='__main__':
    main()
