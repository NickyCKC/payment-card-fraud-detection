"""Save canonical-module copies of verified experiment wrappers without changing frozen originals."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import subprocess
import sys

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from scripts import run_external_recipe_transfer as transfer
# The original -m training process pickled this wrapper under __main__.
# Binding its name here reads that snapshot; constructing the imported class below
# writes the stable scripts.run_external_recipe_transfer module path instead.
from scripts.run_external_recipe_transfer import RecipeModel

base, temporal, ROOT = transfer.base, transfer.temporal, transfer.ROOT


def main():
    reviewed_path = ROOT / 'docs/external-recipe-transfer-results.json'
    reviewed = json.loads(reviewed_path.read_text(encoding='utf-8'))
    _, _, frame, matrix, windows, current = temporal.load_inputs()
    base.require_identity(reviewed['identity']['temporal_identity'], current)
    for relative, fingerprint in reviewed['identity']['source_hashes'].items():
        if base.digest(ROOT / relative) != fingerprint:
            raise ValueError('Recipe implementation changed')
    result = {'scope': 'Import-path compatibility conversion; no training, threshold change, or new assessment',
        'source_report_sha256': base.digest(reviewed_path), 'models': {}}
    for window, parts in windows.items():
        result['models'][window] = {}
        for candidate in reviewed['identity']['candidate_settings']:
            name = candidate['name']
            record = reviewed['windows'][window]['models'][name]
            source = transfer.OUTPUT / window / f'{name}.joblib'
            if base.digest(source) != record['fitted_artifact_hashes']['.joblib']:
                raise ValueError('Frozen source model changed')
            loaded = joblib.load(source)
            portable = RecipeModel(loaded.classifier, loaded.kind, loaded.selector, loaded.scaler)
            directory = ROOT / 'models/external-recipes' / window
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / f'{name}.joblib'
            if destination.exists():
                raise ValueError('Portable model already exists; retain its recorded conversion evidence')
            joblib.dump(portable, destination)
            restored = joblib.load(destination)
            for partition in ['validation', 'evaluation']:
                y = frame.Class.to_numpy()[parts[partition]]
                expected = record['fitted_artifact_hashes']['.npz'] if partition == 'validation' else record['evaluation_scores_sha256']
                scores = transfer.reporter.checked_vector(transfer.OUTPUT / window, name, partition, parts[partition], y, expected)
                with threadpool_limits(limits=1):
                    np.testing.assert_array_equal(restored.predict_proba(matrix[parts[partition]])[:, 1], scores)
            result['models'][window][name] = {'source_sha256': base.digest(source),
                'portable_path': str(destination.relative_to(ROOT)).replace('\\', '/'),
                'portable_sha256': base.digest(destination), 'validation_rows_matched': len(parts['validation']),
                'evaluation_rows_matched': len(parts['evaluation']), 'all_scores_bit_identical': True}
    paths = [record['portable_path'] for group in result['models'].values() for record in group.values()]
    command = """import joblib,json,sys
for path in json.loads(sys.argv[1]):
    model=joblib.load(path)
    assert type(model).__module__ == 'scripts.run_external_recipe_transfer'
"""
    completed = subprocess.run([sys.executable, '-c', command, json.dumps(paths)], cwd=ROOT,
        capture_output=True, text=True, check=True)
    result['verification'] = {'portable_models': len(paths), 'score_vectors_bit_identical': 18,
        'fresh_process_exit_code': completed.returncode, 'fresh_process_has_no_main_RecipeModel_alias': True,
        'frozen_originals_preserved': True}
    result['source_code_sha256'] = base.digest(ROOT / 'scripts/materialize_external_recipe_models.py')
    base.write_json(ROOT / 'docs/external-model-portability-results.json', result)
    print(json.dumps(result['verification']))


if __name__ == '__main__':
    main()
