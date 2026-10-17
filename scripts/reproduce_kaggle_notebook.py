"""Execute pinned Kaggle cells with API-only adaptations and matched boosting controls.

This is the user-requested historical evaluation, including its original
preprocessing/split/evaluation choices. It never loads project transaction splits
or changes policy v1. Run in the separate Python 3.11 notebook environment.
"""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = 'https://www.kaggle.com/api/v1/kernels/pull/janiobachmann/credit-fraud-dealing-with-imbalanced-datasets'
SOURCE_SHA256 = 'a325dc77a2e975277cd5592927f65d8f6d9888c3f8b1f884bea294ce6efe7f06'
DATA_URL = 'https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv'
DATA_SHA256 = '76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def adapt_source(source, data_path):
    replacements = [
        ("'../input/creditcard.csv'",repr(str(data_path))),
        ('.fit_sample(','.fit_resample('),
        ("SMOTE(ratio='minority'","SMOTE(sampling_strategy='minority'"),
        ('from keras.layers.core import Dense','from keras.layers import Dense'),
        ('Adam(lr=','Adam(learning_rate='),
        ('undersample_model.predict_classes(original_Xtest, batch_size=200, verbose=0)',
         'np.argmax(undersample_model.predict(original_Xtest, batch_size=200, verbose=0), axis=1)'),
        ('oversample_model.predict_classes(original_Xtest, batch_size=200, verbose=0)',
         'np.argmax(oversample_model.predict(original_Xtest, batch_size=200, verbose=0), axis=1)'),
    ]
    changes = []
    for old,new in replacements:
        if old in source:
            changes.append({'old':old,'new':new if old!="'../input/creditcard.csv'" else 'local dataset path'})
            source = source.replace(old,new)
    return source,changes


def metrics(labels, predicted, scores=None):
    import numpy as np
    from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                                confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
    y,p = np.asarray(labels),np.asarray(predicted)
    tn,fp,fn,tp = confusion_matrix(y,p,labels=[0,1]).ravel()
    result = {'rows':len(y),'frauds':int(y.sum()),'genuine':int((y==0).sum()),
        'tp':int(tp),'fp':int(fp),'fn':int(fn),'tn':int(tn),
        'accuracy':float(accuracy_score(y,p)),'precision':float(precision_score(y,p,zero_division=0)),
        'recall':float(recall_score(y,p,zero_division=0)),'f1':float(f1_score(y,p,zero_division=0)),
        'false_positive_rate':float(fp/(fp+tn)),
        'roc_auc_hard_predictions':float(roc_auc_score(y,p)),
        'classification_report':classification_report(y,p,output_dict=True,zero_division=0)}
    if scores is not None:
        s = np.asarray(scores,dtype=float)
        if not np.isfinite(s).all() or s.shape!=y.shape:
            raise ValueError('Invalid score vector')
        result.update(average_precision=float(average_precision_score(y,s)),
                      roc_auc_scores=float(roc_auc_score(y,s)),
                      scores_sha256=sha_bytes(s.astype('<f8').tobytes()))
    return result


def model_metrics(model,x,y):
    if hasattr(model,'decision_function'):
        scores = model.decision_function(x)
    else:
        scores = model.predict_proba(x)[:,1]
    return metrics(y,model.predict(x),scores)


class Tee(io.StringIO):
    def write(self,text):
        sys.__stdout__.write(text)
        sys.__stdout__.flush()
        return super().write(text)


def snapshot(index, state, report, output):
    import numpy as np
    def add(name,model,x,y,population):
        report['evaluations'][name] = {'population':population,**model_metrics(model,x,y)}
    if index==15:
        report['splits']['original_train_ids'] = sha_bytes(state['train_index'].astype('<i8').tobytes())
        report['splits']['original_test_ids'] = sha_bytes(state['test_index'].astype('<i8').tobytes())
        state['_original_test_ids'] = state['test_index'].copy()
    if index==33:
        state['_small_train_ids'] = state['X_train'].index.to_numpy()
        state['_small_test_ids'] = state['X_test'].index.to_numpy()
        original = set(state['_original_test_ids'])
        report['splits']['small_train_original_test_overlap'] = len(set(state['_small_train_ids']) & original)
        report['splits']['small_test_original_test_overlap'] = len(set(state['_small_test_ids']) & original)
        report['splits']['small_train_rows'] = len(state['X_train'])
        report['splits']['small_test_rows'] = len(state['X_test'])
        np.savez_compressed(output/'split_ids.npz',original_test=state['_original_test_ids'],
            small_train=state['_small_train_ids'],small_test=state['_small_test_ids'])
    if index==37:
        report['grid_search'] = {name:{'best_params':state[name].best_params_,
                'best_cv_accuracy':float(state[name].best_score_)}
            for name in ['grid_log_reg','grid_knears','grid_svc','grid_tree']}
    if index==39:
        report['near_miss_misaligned_label_positions'] = int(np.sum(state['undersample_ytrain']!=state['original_ytrain']))
    if index==43:
        from sklearn.metrics import roc_auc_score
        report['author_training_cv_roc_auc'] = {name:float(roc_auc_score(state['y_train'],state[var]))
            for name,var in [('logistic','log_reg_pred'),('knn','knears_pred'),('svc','svc_pred'),('tree','tree_pred')]}
    if index==48:
        report['author_nearmiss_cv_metrics'] = {name:float(np.mean(state['undersample_'+name]))
            for name in ['accuracy','precision','recall','f1','auc']}
    if index==50:
        add('author_nearmiss_last_fold_logistic',state['log_reg'],state['original_Xtest'],state['original_ytest'],'original_test')
    if index==53:
        report['author_smote_cv_metrics'] = {name:float(np.mean(state[name+'_lst']))
            for name in ['accuracy','precision','recall','f1','auc']}
        report['author_smote_last_fold_best_params'] = state['rand_log_reg'].best_params_
    if index==56:
        add('author_smote_last_fold_logistic',state['best_est'],state['original_Xtest'],state['original_ytest'],'original_test')
    if index==59:
        add('author_smote_full_logistic',state['log_reg_sm'],state['original_Xtest'],state['original_ytest'],'original_test (supplemental matched evaluation)')
    if index==62:
        for name,var in [('logistic_smote','log_reg_sm'),('knn','knears_neighbors'),('svc','svc'),('tree','tree_clf')]:
            add('author_small_test_'+name,state[var],state['X_test'],state['y_test'],'small_balanced_filtered_test')
    if index==63:
        report['author_final_accuracy_table'] = state['final_df'].to_dict(orient='records')
    if index in [72,79]:
        prefix = 'undersample' if index==72 else 'oversample'
        probabilities = state[prefix+'_predictions'][:,1]
        prediction = state[prefix+'_fraud_predictions']
        report['evaluations']['author_neural_'+prefix] = {'population':'original_test',
            **metrics(state['original_ytest'],prediction,probabilities)}


def matched_controls(state,report,output):
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    params = next(c['params'] for c in json.loads((ROOT/'configs/model_comparison.json').read_text())['candidates']
                  if c['name']=='gradient_boosting')
    predictions = {'label':state['original_ytest']}
    for name,x,y in [('natural',state['original_Xtrain'],state['original_ytrain']),
                     ('smote',state['Xsm_train'],state['ysm_train']),
                     ('small',state['X_train'],state['y_train'])]:
        before = time.perf_counter()
        model = HistGradientBoostingClassifier(**params).fit(x,y)
        elapsed = time.perf_counter()-before
        report['evaluations']['matched_boosting_'+name] = {'population':'original_test',
            'training_rows':len(y),'training_frauds':int(np.sum(y)),'fit_seconds':elapsed,
            **model_metrics(model,state['original_Xtest'],state['original_ytest'])}
        predictions['boosting_'+name] = model.predict_proba(state['original_Xtest'])[:,1]
        if name=='small':
            report['evaluations']['matched_boosting_small_balanced_test'] = {
                'population':'small_balanced_filtered_test',**model_metrics(model,state['X_test'],state['y_test'])}
    for name,var in [('smote_full_logistic','log_reg_sm'),('smote_last_fold_logistic','best_est')]:
        predictions[name] = state[var].decision_function(state['original_Xtest'])
    for name in ['undersample','oversample']:
        predictions['neural_'+name] = state[name+'_predictions'][:,1]
    np.savez_compressed(output/'matched_scores.npz',**predictions)
    report['matched_boosting_params'] = params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/notebook-reproduction/run')
    parser.add_argument('--api-source',type=Path,default=ROOT/'reports/notebook-reproduction/source-api.json')
    parser.add_argument('--data',type=Path,default=ROOT/'data/external/creditcard.csv')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    for path,url in [(args.api_source,SOURCE_URL),(args.data,DATA_URL)]:
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(urlopen(url,timeout=60).read())
    payload = json.loads(args.api_source.read_text(encoding='utf8'))
    source = payload['blob']['source']
    if sha_bytes(source.encode())!=SOURCE_SHA256 or sha_bytes(args.data.read_bytes())!=DATA_SHA256:
        raise ValueError('Source or dataset hash differs from pinned reproduction')
    notebook = json.loads(source)
    os.environ.update(MPLBACKEND='Agg',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2')
    import matplotlib.pyplot as plt
    import numpy as np
    from threadpoolctl import threadpool_limits
    report = {'scope':'User-requested historical notebook evaluation; no delayed labels',
        'source_url':SOURCE_URL,'source_version':payload['metadata']['currentVersionNumber'],
        'source_sha256':SOURCE_SHA256,'dataset_url':DATA_URL,'dataset_sha256':DATA_SHA256,
        'runner_sha256':sha_bytes(Path(__file__).read_bytes().replace(b'\r\n',b'\n')),
        'python':platform.python_version(),'global_seed_added':False,
        'versions':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','imbalanced-learn',
             'tensorflow','keras','seaborn','matplotlib','scipy']},
        'cells':[],'splits':{},'evaluations':{},'status':'running'}
    state = {'__name__':'__notebook__'}
    # Save the unseeded initial state without changing the author's randomness.
    rng = np.random.get_state()
    (args.output/'initial_numpy_rng.json').write_text(json.dumps([rng[0],rng[1].tolist(),*rng[2:]]))
    executed = json.loads(source)
    current_cell = -1
    def save_figures(*unused,**kwargs):
        for number in plt.get_fignums():
            figure = plt.figure(number)
            figure.savefig(args.output/f'cell-{current_cell:02d}-figure-{number}.png',dpi=90)
            plt.close(figure)
    plt.show = save_figures
    try:
        with threadpool_limits(limits=1):
            for index,cell in enumerate(notebook['cells']):
                if cell['cell_type']!='code': continue
                current_cell = index
                text = ''.join(cell['source'])
                adapted,changes = adapt_source(text,args.data.resolve())
                print(f'Executing notebook cell {index}',flush=True)
                before = time.perf_counter()
                capture = Tee()
                with contextlib.redirect_stdout(capture):
                    exec(compile(adapted,f'kaggle_cell_{index}','exec'),state)
                    snapshot(index,state,report,args.output)
                save_figures()
                executed['cells'][index]['source'] = adapted
                executed['cells'][index]['outputs'] = [{'output_type':'stream','name':'stdout','text':capture.getvalue()}]
                report['cells'].append({'index':index,'status':'complete','adaptations':changes,
                    'elapsed_seconds':time.perf_counter()-before,'source_sha256':sha_bytes(adapted.encode())})
                (args.output/'progress.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            matched_controls(state,report,args.output)
        report['status'] = 'complete'
    except Exception as error:
        report.update(status='failed',failed_cell=current_cell,error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        (args.output/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
        (args.output/'executed.ipynb').write_text(json.dumps(executed,indent=2)+'\n',encoding='utf8')
    print('All original code cells and matched boosting controls completed.',flush=True)


if __name__=='__main__':
    main()
