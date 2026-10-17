"""Run selected, pinned community fraud-modeling sections and matched controls."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import ast
import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time
import traceback
from urllib.request import urlopen

from scripts.reproduce_kaggle_notebook import ROOT, DATA_SHA256, Tee, metrics, model_metrics, sha_bytes


def checked_source(payload, entry):
    source = payload['blob']['source']
    metadata = payload['metadata']
    if sha_bytes(source.encode())!=entry['source_sha256'] or metadata['currentVersionNumber']!=entry['version']:
        raise ValueError('Notebook source/version differs from pinned experiment')
    if 'mlg-ulb/creditcardfraud' not in metadata['datasetDataSources']:
        raise ValueError('Notebook is not linked to the requested dataset')
    return json.loads(source)


def preda_constants(source):
    names = {'RFC_METRIC','NUM_ESTIMATORS','NO_JOBS','VALID_SIZE','TEST_SIZE','NUMBER_KFOLDS',
             'RANDOM_STATE','MAX_ROUNDS','EARLY_STOP','OPT_ROUNDS','VERBOSE_EVAL','IS_LOCAL'}
    cleaned = '\n'.join(line for line in source.splitlines() if not line.startswith('%'))
    tree = ast.parse(cleaned)
    assignments = [n for n in tree.body if isinstance(n,ast.Assign) and
                   all(isinstance(t,ast.Name) and t.id in names for t in n.targets)]
    if {t.id for n in assignments for t in n.targets}!=names:
        raise ValueError('Source constants differ from expected definitions')
    for node in assignments:
        ast.literal_eval(node.value)  # The import prelude accepts literal constants only.
    return '\n'.join(ast.unparse(n) for n in assignments)


def adapt(key,index,source,data_path,threads):
    changes = []
    if key=='dobal' and index==3:
        source = source.replace('"/kaggle/input/datasets/organizations/mlg-ulb/creditcardfraud/creditcard.csv"',repr(str(data_path)))
        changes.append('Dataset path only')
    if key=='dobal' and index==28:
        source = '# imbalanced-learn is already installed from the separate pinned dependency lock.'
        changes.append('Preinstalled dependency instead of notebook shell install')
    if key=='dobal' and 'n_jobs=-1' in source:
        source = source.replace('n_jobs=-1',f'n_jobs={threads}')
        changes.append(f'Execution resource cap: RF jobs {threads}; tree settings unchanged')
    if key=='bansal' and index==1:
        source = source.replace('"../input/creditcardfraud/creditcard.csv"',repr(str(data_path)))
        changes.append('Dataset path only')
    if key=='bansal' and index==7:
        source = source.replace("linewidth='1'",'linewidth=1')
        changes.append('Matplotlib numeric line-width compatibility; values and model choices unchanged')
    if key=='preda' and index==96:
        source += f"\nparams['nthread'] = {threads}\n"
        changes.append(f'Execution resource cap: XGBoost threads {threads}; tree settings unchanged')
    return source,changes


def install_split_recorder(state):
    """Add row indices to the same single split operation without changing its RNG."""
    import numpy as np
    original = state['train_test_split']
    def recording_split(x,y,**kwargs):
        tx,vx,ty,vy,ti,vi = original(x,y,np.arange(len(y)),**kwargs)
        state['_representation_train_indices'],state['_representation_validation_indices'] = ti,vi
        return tx,vx,ty,vy
    state['train_test_split'] = recording_split


def record_model(report,scores,name,model,x,y,population,original_evaluation=True):
    import numpy as np
    score = model.decision_function(x) if hasattr(model,'decision_function') else model.predict_proba(x)[:,1]
    report['evaluations'][name] = {'population':population,'source_evaluation':original_evaluation,
                                 **metrics(y,model.predict(x),score)}
    scores[name] = np.asarray(score)
    scores[population+'_labels'] = np.asarray(y)


def hook(key,index,s,report,scores):
    import numpy as np
    if key=='preda':
        if index==52:
            report['splits'] = {name:{'rows':len(s[name]),'frauds':int(s[name].Class.sum()),
                'row_ids_sha256':sha_bytes(s[name].index.to_numpy(dtype='<i8').tobytes())}
                for name in ['train_df','valid_df','test_df']}
        if index in [66,79]:
            name = 'random_forest' if index==66 else 'adaboost'
            record_model(report,scores,name,s['clf'],s['valid_df'][s['predictors']],s['valid_df'].Class,'preda_validation')
            report['evaluations'][name]['author_roc_auc_hard_predictions'] = report['evaluations'][name]['roc_auc_hard_predictions']
            record_model(report,scores,name+'_supplemental_test',s['clf'],s['test_df'][s['predictors']],
                         s['test_df'].Class,'preda_test',False)
        if index==105:
            probability = np.asarray(s['preds'])
            report['evaluations']['xgboost'] = {'population':'preda_test','source_evaluation':True,
                'author_primary_metric':'continuous-score ROC-AUC; class metrics at 0.5 are supplemental',
                'best_iteration':s['model'].best_iteration,
                **metrics(s['test_df'].Class,(probability>.5).astype(int),probability)}
            scores['xgboost'],scores['preda_test_labels'] = probability,s['test_df'].Class.to_numpy()
    elif key=='dobal':
        if index==12:
            report['splits'] = {name:{'rows':len(s[name]),'frauds':int(s['y_'+name[2:]].sum()),
                'row_ids_sha256':sha_bytes(s[name].index.to_numpy(dtype='<i8').tobytes())} for name in ['x_train','x_test']}
        if index==20:
            fraud_scores = -s['iso'].decision_function(s['x_test'])
            report['evaluations']['isolation_forest'] = {'population':'dobal_test','source_evaluation':True,
                **metrics(s['y_test'],s['pred_iso'],fraud_scores)}
            scores['isolation_forest'],scores['dobal_test_labels'] = fraud_scores,s['y_test'].to_numpy()
        if index==26:
            record_model(report,scores,'weighted_random_forest',s['rf'],s['x_test'],s['y_test'],'dobal_test')
        if index==54:
            record_model(report,scores,'smote_random_forest',s['rf'],s['x_test'],s['y_test'],'dobal_test')
    elif key=='bansal' and index==25:
        record_model(report,scores,'autoencoder_logistic',s['clf'],s['val_x'],s['val_y'],'bansal_representation_validation')
        report['splits'] = {'autoencoder_normal_rows_supplied':2000,'autoencoder_validation_fraction':.2,
            'representation_rows':len(s['rep_y']),'normal_representation_rows':len(s['norm_hid_rep']),
            'fraud_representation_rows':len(s['fraud_hid_rep']),
            'train_rows':len(s['train_y']),'validation_rows':len(s['val_y']),
            'validation_frauds':int(s['val_y'].sum()),
            'train_indices_sha256':sha_bytes(s['_representation_train_indices'].astype('<i8').tobytes()),
            'validation_indices_sha256':sha_bytes(s['_representation_validation_indices'].astype('<i8').tobytes())}


def fit_control(report,scores,name,x,y,targets):
    from sklearn.ensemble import HistGradientBoostingClassifier
    params = next(c['params'] for c in json.loads((ROOT/'configs/model_comparison.json').read_text())['candidates']
                  if c['name']=='gradient_boosting')
    before = time.perf_counter()
    model = HistGradientBoostingClassifier(**params).fit(x,y)
    elapsed = time.perf_counter()-before
    for suffix,test_x,test_y,population in targets:
        label = name+suffix
        record_model(report,scores,label,model,test_x,test_y,population,False)
        report['evaluations'][label].update(training_rows=len(y),training_frauds=int(sum(y)),
                                          model_params=params,fit_seconds=elapsed)


def controls(key,s,report,scores):
    if key=='preda':
        fit_control(report,scores,'our_boosting',s['train_df'][s['predictors']],s['train_df'].Class,
            [('_validation',s['valid_df'][s['predictors']],s['valid_df'].Class,'preda_validation'),
             ('_test',s['test_df'][s['predictors']],s['test_df'].Class,'preda_test')])
    elif key=='dobal':
        for name,x,y in [('natural',s['x_train'],s['y_train']),('smote',s['x_train_smote'],s['y_train_smote'])]:
            fit_control(report,scores,'our_boosting_'+name,x,y,[('',s['x_test'],s['y_test'],'dobal_test')])
    else:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        population = 'bansal_representation_validation'
        fit_control(report,scores,'our_boosting_latent',s['train_x'],s['train_y'],[('',s['val_x'],s['val_y'],population)])
        raw = np.concatenate([s['x_norm'][:3000],s['x_fraud']])
        train_idx,val_idx = s['_representation_train_indices'],s['_representation_validation_indices']
        fit_control(report,scores,'our_boosting_raw',raw[train_idx],s['train_y'],[('',raw[val_idx],s['val_y'],population)])
        raw_logistic = LogisticRegression(solver='lbfgs').fit(raw[train_idx],s['train_y'])
        record_model(report,scores,'raw_logistic_control',raw_logistic,raw[val_idx],s['val_y'],population,False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebook',choices=['preda','dobal','bansal'])
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    config_path = ROOT/'configs/kaggle_survey.json'
    config = json.loads(config_path.read_text())
    entry = config['notebooks'][args.notebook]
    source_path = ROOT/'reports/kaggle-survey/sources'/f"{entry['ref'].replace('/','__')}.json"
    if not source_path.exists():
        source_path.parent.mkdir(parents=True,exist_ok=True)
        source_path.write_bytes(urlopen('https://www.kaggle.com/api/v1/kernels/pull/'+entry['ref'],timeout=60).read())
    payload = json.loads(source_path.read_text(encoding='utf8'))
    notebook = checked_source(payload,entry)
    data_path = ROOT/'data/external/creditcard.csv'
    if sha_bytes(data_path.read_bytes())!=DATA_SHA256 or config['label_delay_days']!=0:
        raise ValueError('Require original dataset and immediate-label experiment')
    output = (args.output or ROOT/'reports/kaggle-survey/runs'/args.notebook).resolve()
    output.mkdir(parents=True,exist_ok=False)
    os.environ.update(MPLBACKEND='Agg',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2')
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from threadpoolctl import threadpool_limits
    report = {'notebook':entry,'scope':'Original dataset; selected source evaluations, no label delay or policy promotion',
        'dataset_sha256':DATA_SHA256,'config_sha256':sha_bytes(config_path.read_bytes().replace(b'\r\n',b'\n')),
        'runner_sha256':sha_bytes(Path(__file__).read_bytes().replace(b'\r\n',b'\n')),
        'python':platform.python_version(),'versions':{p:importlib.metadata.version(p) for p in
            ['numpy','pandas','scikit-learn','imbalanced-learn','tensorflow','keras','xgboost','seaborn','matplotlib']},
        'cells':[],'evaluations':{},'status':'running'}
    selected = [i for i,c in enumerate(notebook['cells']) if c['cell_type']=='code'] if entry['cells']=='all_code' else entry['cells']
    s = {'__name__':'__notebook__'}
    scores,executed = {},[]
    current = -1
    def save_figures(*unused,**kwargs):
        for number in plt.get_fignums():
            plt.figure(number).savefig(output/f'cell-{current:02d}-figure-{number}.png',dpi=90)
            plt.close(number)
    plt.show = save_figures
    if args.notebook=='preda':
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import roc_auc_score
        from sklearn.ensemble import RandomForestClassifier,AdaBoostClassifier
        import xgboost as xgb
        s.update(np=np,pd=pd,train_test_split=train_test_split,roc_auc_score=roc_auc_score,
                 RandomForestClassifier=RandomForestClassifier,AdaBoostClassifier=AdaBoostClassifier,xgb=xgb)
        exec(preda_constants(''.join(notebook['cells'][3]['source'])),s)
        s['PATH'] = str(data_path.parent)
        report['prelude'] = 'Source constant assignments from cell 3; required imports; local PATH. No model definitions rewritten.'
    original_cwd = Path.cwd()
    try:
        os.chdir(output)
        with threadpool_limits(limits=1):
            for index in selected:
                current = index
                if args.notebook=='bansal' and index==25: install_split_recorder(s)
                source,changes = adapt(args.notebook,index,''.join(notebook['cells'][index]['source']),data_path,config['resource_threads'])
                print(f'{args.notebook}: executing source cell {index}',flush=True)
                capture,before = Tee(),time.perf_counter()
                with contextlib.redirect_stdout(capture):
                    exec(compile(source,f'{args.notebook}_cell_{index}','exec'),s)
                    hook(args.notebook,index,s,report,scores)
                save_figures()
                executed.append({'cell_type':'code','metadata':{'original_cell_index':index},'source':source,
                    'execution_count':len(executed)+1,'outputs':[{'output_type':'stream','name':'stdout','text':capture.getvalue()}]})
                report['cells'].append({'index':index,'adaptations':changes,'status':'complete',
                    'elapsed_seconds':time.perf_counter()-before,'executed_source_sha256':sha_bytes(source.encode())})
                (output/'progress.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            controls(args.notebook,s,report,scores)
        np.savez_compressed(output/'scores.npz',**scores)
        report.update(status='complete',executed_source_cells=len(selected))
    except Exception as error:
        report.update(status='failed',failed_cell=current,error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        os.chdir(original_cwd)
        (output/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
        (output/'executed-sections.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':5,
            'metadata':{'source_ref':entry['ref'],'selected_original_cells':selected},'cells':executed},indent=2)+'\n',encoding='utf8')
    print(f'{args.notebook}: all {len(selected)} selected cells and controls completed.',flush=True)


if __name__=='__main__': main()
