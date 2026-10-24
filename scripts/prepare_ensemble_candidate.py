"""Retain existing window-3 members, export native CatBoost and prove exact replay/bundle restoration."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from scripts import ensemble_candidate as scoring
from scripts import vote_seed_blends as experiment

ROOT, base = scoring.ROOT, experiment.base


def main():
    config, frame, windows, sources, identity = experiment.load_inputs(experiment.OUTPUT)
    freeze = json.loads((experiment.OUTPUT/'freeze.json').read_text(encoding='utf-8'))
    base.require_identity(freeze['identity'], identity)
    window = 'window_3'
    directory = ROOT/'models/ensemble-candidate-v1'
    directory.mkdir(parents=True, exist_ok=True)
    forests, paths = [], []
    for seed, source in zip(scoring.SEEDS, config['sources'][:3]):
        original = ROOT/source['run']/window/f"{source['model']}.joblib"
        destination = directory/f'forest_{seed}.joblib'
        if destination.exists() and scoring.digest(destination) != scoring.digest(original):
            raise ValueError('Existing retained forest differs; create an explicit new version')
        if not destination.exists():
            shutil.copy2(original, destination)
        paths.append(destination.relative_to(ROOT).as_posix())
        forests.append(joblib.load(destination))
    portability = json.loads((ROOT/'docs/external-model-portability-results.json').read_text(encoding='utf-8'))
    portable = portability['models'][window]['preda_catboost']
    if (scoring.digest(ROOT/portable['portable_path']) != portable['portable_sha256'] or
            portable['source_sha256'] != sources[3]['windows'][window]['models']['preda_catboost']['fitted_artifact_hashes']['.joblib']):
        raise ValueError('Portable CatBoost binding changed')
    wrapper = joblib.load(ROOT/portable['portable_path'])
    if wrapper.kind != 'preda_catboost' or wrapper.selector is not None or wrapper.scaler is not None:
        raise ValueError('Unexpected CatBoost preprocessing')
    cat_path = directory/'catboost.cbm'
    if not cat_path.exists():
        wrapper.classifier.save_model(str(cat_path))
    policy = {'candidate_id':'original-card-unanimous-v1', 'ordered_inputs':scoring.INPUT_COLUMNS,
        'forest_seeds':scoring.SEEDS, 'forest_models':paths, 'catboost_model':cat_path.relative_to(ROOT).as_posix(),
        'member_thresholds':[p['threshold'] for p in freeze['windows'][window]['member_validation_points']],
        'weights':[.75,.25], 'comparison':'>=', 'votes_required':3, 'versions':scoring.versions(),
        'scope':'Retained window-3 development ensemble; pooled three-refit evidence is not single-model performance',
        'source_window':window, 'source_freeze_sha256':scoring.digest(experiment.OUTPUT/'freeze.json'),
        'files_sha256':{p:scoring.digest(ROOT/p) for p in [*paths,cat_path.relative_to(ROOT).as_posix(),*scoring.BOUND_SOURCE]}}
    manifest = ROOT/scoring.POLICY
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != policy:
        raise ValueError('Retained ensemble policy differs; explicitly version any change')
    if not manifest.exists():
        base.write_json(manifest, policy)
    candidate = scoring.load_ensemble()
    verification = {}
    for partition in ['validation','evaluation']:
        labels, arrays = experiment.source_scores(config, sources, frame, window, windows[window][partition], partition)
        matrix = frame.loc[:,scoring.INPUT_COLUMNS].to_numpy()[windows[window][partition]]
        with threadpool_limits(limits=1):
            actual_forests = [m.predict_proba(matrix)[:,1] for m in candidate.forests]
            actual_cat = candidate.catboost.predict_proba(matrix, thread_count=1)[:,1]
        for actual, expected in zip([*actual_forests,actual_cat],arrays):
            np.testing.assert_array_equal(actual, expected)
        expected_votes = experiment.combine(*arrays,'unanimous',member_thresholds=policy['member_thresholds'])
        actual_votes = np.sum([(.75*a+.25*actual_cat)>=t for a,t in zip(actual_forests,policy['member_thresholds'])],axis=0)
        np.testing.assert_array_equal(actual_votes,expected_votes)
        point = base.add_f1(base.measurements(labels,actual_votes,3))
        verification[partition] = {'rows':len(labels),'four_score_vectors_bit_identical':True,
            'all_vote_counts_and_decisions_identical':True,'counts':{k:point[k] for k in ['tp','fp','fn','tn']}}
    members = [scoring.POLICY,*scoring.BOUND_SOURCE,*paths,cat_path.relative_to(ROOT).as_posix(),
        'requirements.txt','LICENSE','THIRD_PARTY_NOTICES.md']
    bundle = ROOT/'models/exports/ensemble-candidate-v1.zip'
    bundle.parent.mkdir(parents=True,exist_ok=True)
    if not bundle.exists():
        # Publish the archive only after every member has been written successfully.
        with tempfile.TemporaryDirectory(prefix='ensemble-package-',dir=bundle.parent) as folder:
            temporary = Path(folder)/bundle.name
            with zipfile.ZipFile(temporary,'x',compression=zipfile.ZIP_DEFLATED) as archive:
                for relative in members:
                    archive.write(ROOT/relative,relative)
            temporary.replace(bundle)
    with zipfile.ZipFile(bundle) as archive:
        if set(archive.namelist()) != set(members) or archive.testzip() is not None:
            raise ValueError('Ensemble archive members changed')
        for relative in members:
            content = archive.read(relative)
            if not relative.endswith(('.joblib','.cbm')):
                content = content.replace(b'\r\n',b'\n')
                current = (ROOT/relative).read_bytes().replace(b'\r\n',b'\n')
            else:
                current = (ROOT/relative).read_bytes()
            if content != current:
                raise ValueError(f'Archive content changed: {relative}')
        with tempfile.TemporaryDirectory(prefix='ensemble-restore-',dir=ROOT/'reports') as folder:
            restored = Path(folder).resolve()
            if any(not (restored/n).resolve().is_relative_to(restored) for n in archive.namelist()):
                raise ValueError('Unsafe archive path')
            archive.extractall(restored)
            environment = dict(os.environ)
            environment.pop('PYTHONPATH',None)
            code = 'import sys; from pathlib import Path; from scripts import ensemble_candidate as s; assert Path(s.__file__).resolve().is_relative_to(Path.cwd()); assert "scripts.run_external_recipe_transfer" not in sys.modules; s.main()'
            example = ROOT/'examples/original_card_payment.json'
            result = subprocess.run([sys.executable,'-c',code,'--input',str(example)],cwd=restored,env=environment,
                capture_output=True,text=True,check=True)
            if json.loads(result.stdout) != candidate.score(json.loads(example.read_text(encoding='utf-8'))):
                raise ValueError('Restored ensemble CLI differs')
    output = {'candidate_id':policy['candidate_id'],'policy_sha256':scoring.digest(manifest),
        'bundle_path':bundle.relative_to(ROOT).as_posix(),'bundle_sha256':scoring.digest(bundle),
        'retained_window':window,'verification':verification,'isolated_fresh_process_restore_passed':True,
        'native_catboost_export_no_experiment_wrapper_imports':True,
        'source_code_sha256':scoring.digest(ROOT/'scripts/prepare_ensemble_candidate.py'),
        'scope':'Consistency replay of already observed data, not a new independent assessment'}
    base.write_json(ROOT/'docs/ensemble-retention-results.json',output)
    print(json.dumps(output),flush=True)


if __name__ == '__main__':
    main()
