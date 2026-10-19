"""Apply two source-pinned community recipes and a feature-transfer control to fixed temporal windows."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import ast
import copy
import hashlib
import importlib.metadata
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts import run_forest_time_views as prior
from scripts import run_forest_feature_coverage as coverage
from scripts import report_forest_leaf_experiment as reporter
from scripts.external_recipe_features import HugoFeatureSelection

engine, base, temporal = prior.engine, prior.base, prior.temporal
ROOT = base.ROOT
CONFIG = ROOT / 'configs/external_recipe_transfer.json'
OUTPUT = ROOT / 'reports/external-recipe-transfer'
reference_audit = coverage.TimeReferenceAudit


def fetch_sources():
    from urllib.request import Request, urlopen
    protocol = json.loads(CONFIG.read_text(encoding='utf-8'))
    for entry in protocol['sources'].values():
        path = ROOT / entry['local_path']
        if path.exists():
            continue
        with urlopen(Request('https://www.kaggle.com/api/v1/kernels/pull/' + entry['ref'],
                             headers={'User-Agent': 'Mozilla/5.0'}), timeout=60) as response:
            payload = json.load(response)
        if (hashlib.sha256(payload['blob']['source'].encode()).hexdigest() != entry['source_sha256'] or
                payload['metadata']['currentVersionNumber'] != entry['version']):
            raise ValueError('Live source differs from pinned version; retain the original snapshot')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding='utf-8')
    print(json.dumps(checked_sources(protocol)))


def checked_sources(protocol):
    result = {}
    for key, entry in protocol['sources'].items():
        payload = json.loads((ROOT / entry['local_path']).read_text(encoding='utf-8'))
        source = payload['blob']['source']
        if (hashlib.sha256(source.encode()).hexdigest() != entry['source_sha256'] or
                payload['metadata']['currentVersionNumber'] != entry['version'] or
                'mlg-ulb/creditcardfraud' not in payload['metadata']['datasetDataSources']):
            raise ValueError('Community source/version/dataset differs from pinned recipe')
        result[key] = json.loads(source)
    # Validate literal model settings against source AST without executing downloaded code.
    hugo = ast.parse(''.join(result['hugo']['cells'][47]['source']))
    params = next(ast.literal_eval(node.value) for node in ast.walk(hugo)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'best_params' for t in node.targets))
    if params != {k: protocol['hugo_params'][k] for k in params}:
        raise ValueError('LightGBM configuration differs from the author preset')
    call = next(node for node in ast.walk(ast.parse(''.join(result['preda']['cells'][82]['source'])))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'CatBoostClassifier')
    constants = {'RANDOM_STATE': 2018, 'VERBOSE_EVAL': 50}
    source_params = {kw.arg: constants[kw.value.id] if isinstance(kw.value, ast.Name) else ast.literal_eval(kw.value) for kw in call.keywords}
    if source_params != {k: protocol['preda_params'][k] for k in source_params}:
        raise ValueError('CatBoost settings differ from source literals')
    return {key: {'version': entry['version'], 'source_sha256': entry['source_sha256'], 'ref': entry['ref']}
        for key, entry in protocol['sources'].items()}


class RecipeModel:
    def __init__(self, classifier, kind, selector=None, scaler=None):
        self.classifier, self.kind, self.selector, self.scaler = classifier, kind, selector, scaler

    def transformed(self, X):
        if self.selector is None:
            return X
        return self.scaler.transform(self.selector.transform(X))

    def predict_proba(self, X):
        values = self.transformed(X)
        if self.kind == 'preda_catboost':
            return self.classifier.predict_proba(values, thread_count=1)
        return self.classifier.predict_proba(values)

    def predict(self, X):
        values = self.transformed(X)
        if self.kind == 'preda_catboost':
            return self.classifier.predict(values, thread_count=1).reshape(-1)
        return self.classifier.predict(values)


def fit_candidate(candidate, matrix, labels, settings):
    kind = candidate['kind']
    selector = scaler = None
    started = time.perf_counter()
    with threadpool_limits(limits=4), warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter('always')
        if kind in ['hugo_lightgbm', 'hugo_features_forest']:
            selector = HugoFeatureSelection().fit(matrix, labels)
            scaler = StandardScaler()
            values = scaler.fit_transform(selector.transform(matrix))
            if kind == 'hugo_lightgbm':
                from lightgbm import LGBMClassifier
                classifier = LGBMClassifier(**settings['hugo_params'])
            else:
                classifier = RandomForestClassifier(**settings['forest_params'])
        elif kind == 'preda_catboost':
            from catboost import CatBoostClassifier
            values = matrix
            classifier = CatBoostClassifier(**settings['preda_params'])
        else:
            raise ValueError('Unknown source recipe')
        classifier.fit(values, labels)
    elapsed = time.perf_counter() - started
    if kind != 'preda_catboost':
        classifier.set_params(n_jobs=1)
    model = RecipeModel(classifier, kind, selector, scaler)
    metadata = {'rows_before': len(labels), 'rows_after': len(labels), 'frauds_after': int(np.sum(labels)),
        'fit_seconds_including_feature_selection': elapsed, 'warnings': [str(m.message) for m in messages],
        'scope': 'Every supplied training row fits the classifier; any RUS is for feature selection only',
        'fitted_trees': int(getattr(classifier, 'tree_count_', getattr(classifier, 'n_estimators_', getattr(classifier, 'n_estimators', 0))))}
    metadata['resolved_classifier_parameters_at_serialization'] = (classifier.get_all_params()
        if kind == 'preda_catboost' else classifier.get_params())
    if selector is not None:
        metadata.update(selected_columns=selector.selected_columns_, correlation_cutoff=selector.correlation_cutoff_,
            selection_genuine=int(selector.selection_class_counts_[0]), selection_frauds=int(selector.selection_class_counts_[1]),
            selection_indices_sha256=hashlib.sha256(selector.selection_indices_.astype('<i8').tobytes()).hexdigest())
    return model, metadata


def load_inputs():
    protocol = json.loads(CONFIG.read_text(encoding='utf-8'))
    sources = checked_sources(protocol)
    if protocol['label_delay_days'] != 0:
        raise ValueError('Expected zero simulated delay')
    versions = {name: importlib.metadata.version(name) for name in protocol['library_versions']}
    if versions != protocol['library_versions']:
        raise ValueError('External dependency versions changed')
    _, settings, frame, matrix, windows, previous_identity = temporal.load_inputs()
    if (protocol['false_positive_targets'] != settings['false_positive_targets'] or
            protocol['primary_false_positive_target'] != settings['primary_false_positive_target']):
        raise ValueError('Operating targets changed')
    source = ROOT / protocol['reference_run']
    reference = reference_audit.reconcile(source)
    original = next(c for c in reference['identity']['candidate_settings'] if c['name'] == protocol['reference_model'])
    settings = {**settings, 'candidates': protocol['candidates'], 'hugo_params': protocol['hugo_params'],
        'preda_params': protocol['preda_params'], 'forest_params': copy.deepcopy(original['params'])}
    identity = {'temporal_identity': previous_identity, 'reference_identity': reference['identity'],
        'protocol': protocol, 'candidate_settings': settings['candidates'], 'source_recipes': sources, 'external_versions': versions,
        'reference_results_sha256': base.digest(source / 'results.json'), 'reference_freeze_sha256': reference['freeze_sha256'],
        'source_hashes': {name: base.digest(ROOT / name) for name in ['configs/external_recipe_transfer.json',
            'scripts/run_external_recipe_transfer.py', 'scripts/external_recipe_features.py',
            'scripts/run_forest_feature_coverage.py', 'scripts/run_forest_time_views.py',
            'scripts/development_experiment.py', 'requirements-external.txt']}}
    return protocol, settings, frame, matrix, windows, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['fetch-sources', 'fit', 'evaluate', 'report'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.phase == 'fetch-sources':
        fetch_sources()
    elif args.phase == 'fit':
        engine.fit(load_inputs, args.output, fit_candidate=fit_candidate)
    elif args.phase == 'evaluate':
        engine.evaluate(load_inputs, args.output)
    else:
        report = reporter.reconcile(args.output, experiment=sys.modules[__name__])
        # Four-model comparison: avoid the older three-model plotting layout.
        base.write_json(ROOT / 'docs/external-recipe-transfer-results.json', report)
        print(json.dumps(report['verification']), flush=True)
        print(json.dumps(report['summary']['models']), flush=True)


if __name__ == '__main__':
    main()
