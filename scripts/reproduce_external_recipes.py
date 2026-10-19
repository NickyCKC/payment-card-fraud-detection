"""Recipe-level reproductions on the two authors' native populations; no notebook execution claim."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from scripts import run_external_recipe_transfer as transfer
from scripts.reproduce_kaggle_notebook import metrics

base, temporal, ROOT = transfer.base, transfer.temporal, transfer.ROOT
OUTPUT = ROOT / 'reports/external-recipe-native'


def native_partitions(labels):
    labels = np.asarray(labels)
    order = pd.Series(np.arange(len(labels))).sample(frac=1, random_state=1).to_numpy()
    hugo_train, hugo_test = train_test_split(order, test_size=.2, stratify=labels[order], shuffle=True, random_state=1)
    preda_train, preda_test = train_test_split(np.arange(len(labels)), test_size=.2, shuffle=True, random_state=2018)
    preda_train, preda_validation = train_test_split(preda_train, test_size=.2, shuffle=True, random_state=2018)
    return {'hugo_lightgbm': {'train': hugo_train, 'evaluation': hugo_test, 'population': 'Author stratified test'},
        'preda_catboost': {'train': preda_train, 'evaluation': preda_validation,
            'unused_test': preda_test, 'population': 'Author original validation'}}


def context():
    protocol = json.loads(transfer.CONFIG.read_text(encoding='utf-8'))
    sources = transfer.checked_sources(protocol)
    versions = {name: importlib.metadata.version(name) for name in protocol['library_versions']}
    if versions != protocol['library_versions'] or protocol['label_delay_days'] != 0:
        raise ValueError('Native recipe versions/delay changed')
    _, _, frame, matrix, _, data_identity = temporal.load_inputs()
    parts = native_partitions(frame.Class.to_numpy())
    identity = {'data_identity': data_identity, 'protocol': protocol, 'sources': sources, 'versions': versions,
        'source_hashes': {name: base.digest(ROOT / name) for name in [
            'scripts/reproduce_external_recipes.py', 'scripts/run_external_recipe_transfer.py',
            'scripts/external_recipe_features.py', 'configs/external_recipe_transfer.json', 'requirements-external.txt']}}
    return protocol, frame, matrix, parts, identity


def scoped_identity(identity, name, parts):
    return {'context': identity, 'name': name, 'row_hashes': {key: hashlib.sha256(value.astype('<i8').tobytes()).hexdigest()
        for key, value in parts.items() if isinstance(value, np.ndarray)}}


def fit(output):
    protocol, frame, matrix, partitions, identity = context()
    if (output / 'freeze.json').exists():
        raise ValueError('Native recipes already frozen')
    output.mkdir(parents=True, exist_ok=True)
    frozen = {'identity': identity, 'models': {}}
    settings = {'hugo_params': protocol['hugo_params'], 'preda_params': protocol['preda_params']}
    for name, parts in partitions.items():
        model_identity = scoped_identity(identity, name, parts)
        checkpoint = base.checked_checkpoint(output, name, model_identity)
        if checkpoint is None:
            print(name, 'fitting source-native training population', flush=True)
            model, metadata = transfer.fit_candidate({'kind': name}, matrix[parts['train']],
                frame.Class.to_numpy()[parts['train']], settings)
            joblib.dump(model, output / f'{name}.joblib')
            np.savez_compressed(output / f'{name}.npz', **{k: v for k, v in parts.items() if isinstance(v, np.ndarray)})
            with threadpool_limits(limits=1):
                np.testing.assert_array_equal(model.predict_proba(matrix[parts['train'][:64]]),
                    joblib.load(output / f'{name}.joblib').predict_proba(matrix[parts['train'][:64]]))
            checkpoint = {'identity': model_identity, 'training': metadata,
                'artifact_hashes': {suffix: base.digest(output / f'{name}{suffix}') for suffix in ['.joblib', '.npz']}}
            base.write_json(output / f'{name}.json', checkpoint)
        frozen['models'][name] = base.digest(output / f'{name}.json')
    base.require_identity(identity, context()[-1])
    base.write_json(output / 'freeze.json', frozen)
    print('Both native recipe fits frozen; no evaluation predictions yet.', flush=True)


def evaluate(output):
    _, frame, matrix, partitions, identity = context()
    frozen = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    base.require_identity(frozen['identity'], identity)
    with (output / 'evaluation-started.json').open('x', encoding='utf-8') as marker:
        json.dump({'freeze_sha256': base.digest(output / 'freeze.json')}, marker)
    result = {'identity': identity, 'freeze_sha256': base.digest(output / 'freeze.json'),
        'scope': 'Independent recipe implementation with current pinned libraries; not full native notebook execution or historical byte equivalence',
        'models': {}}
    for name, parts in partitions.items():
        if base.digest(output / f'{name}.json') != frozen['models'][name]:
            raise ValueError('Frozen native checkpoint changed')
        checkpoint = base.checked_checkpoint(output, name, scoped_identity(identity, name, parts))
        model = joblib.load(output / f'{name}.joblib')
        y = frame.Class.to_numpy()[parts['evaluation']]
        with threadpool_limits(limits=1):
            probability = model.predict_proba(matrix[parts['evaluation']])[:, 1]
            predicted = model.predict(matrix[parts['evaluation']]).astype(int)
        path = output / f'{name}-evaluation.npz'
        np.savez_compressed(path, indices=parts['evaluation'], labels=y, scores=probability, predicted=predicted)
        measured = metrics(y, predicted, probability)
        from sklearn.metrics import average_precision_score, matthews_corrcoef
        measured['average_precision_hard_predictions'] = float(average_precision_score(y, predicted))
        measured['matthews_correlation'] = float(matthews_corrcoef(y, predicted))
        result['models'][name] = {'population': parts['population'], 'training': checkpoint['training'],
            'train_rows': len(parts['train']), 'train_frauds': int(frame.Class.to_numpy()[parts['train']].sum()),
            'evaluation': measured, 'scores_sha256': base.digest(path), 'native_default_decisions': True,
            'source_primary_metrics': ('MCC, F1, AP and ROC AUC on hard predictions' if name == 'hugo_lightgbm'
                                       else 'ROC AUC on hard predictions')}
        base.write_json(output / 'results.json', result)
    result['complete'] = True
    base.write_json(output / 'results.json', result)
    print(json.dumps({name: record['evaluation'] for name, record in result['models'].items()}), flush=True)


def report(output):
    _, frame, _, partitions, identity = context()
    result = json.loads((output / 'results.json').read_text(encoding='utf-8'))
    base.require_identity(result['identity'], identity)
    if not result.get('complete') or result['freeze_sha256'] != base.digest(output / 'freeze.json'):
        raise ValueError('Native results incomplete or freeze changed')
    frozen = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    base.require_identity(frozen['identity'], identity)
    from sklearn.metrics import average_precision_score, matthews_corrcoef
    for name, parts in partitions.items():
        record = result['models'][name]
        if base.digest(output / f'{name}.json') != frozen['models'][name]:
            raise ValueError('Native checkpoint metadata changed')
        checkpoint = base.checked_checkpoint(output, name, scoped_identity(identity, name, parts))
        if checkpoint['training'] != record['training']:
            raise ValueError('Native training metadata changed')
        path = output / f'{name}-evaluation.npz'
        if base.digest(path) != record['scores_sha256']:
            raise ValueError('Native outcome scores changed')
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved['indices'], parts['evaluation'])
            np.testing.assert_array_equal(saved['labels'], frame.Class.to_numpy()[parts['evaluation']])
            measured = metrics(saved['labels'], saved['predicted'], saved['scores'])
            measured['average_precision_hard_predictions'] = float(average_precision_score(saved['labels'], saved['predicted']))
            measured['matthews_correlation'] = float(matthews_corrcoef(saved['labels'], saved['predicted']))
        if measured != record['evaluation']:
            raise ValueError('Native outcome metrics disagree')
    result['verification'] = {'saved_vectors_reconciled': 2, 'default_decisions_preserved': True,
        'cross_author_populations_not_pooled': True, 'original_final_evaluator_invoked': False}
    base.write_json(ROOT / 'docs/external-recipe-native-results.json', result)
    print(json.dumps(result['verification']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['fit', 'evaluate', 'report'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    {'fit': fit, 'evaluate': evaluate, 'report': report}[args.phase](args.output)


if __name__ == '__main__':
    main()
