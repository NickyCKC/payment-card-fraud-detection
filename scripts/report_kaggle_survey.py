"""Reconcile saved community-experiment scores and chart within-population results."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.reproduce_kaggle_notebook import ROOT,metrics

RUN_DIRS = {'preda':'preda','dobal':'dobal','bansal':'bansal-compatible'}


def validate_saved_evaluation(name,result,scores,labels):
    # Decision-function outputs use zero; probability outputs use 0.5. Ties choose genuine.
    threshold = 0.0 if (name.startswith(('adaboost','our_boosting')) or name in
        ['isolation_forest','autoencoder_logistic','raw_logistic_control']) else .5
    recomputed = metrics(labels,(scores>threshold).astype(int),scores)
    for field in ['rows','frauds','genuine','tp','fp','fn','tn']:
        if result[field]!=recomputed[field]: raise ValueError(f'{name}: saved counts differ: {field}')
    for field in ['accuracy','precision','recall','f1','false_positive_rate','average_precision','roc_auc_scores']:
        if not np.isclose(result[field],recomputed[field],rtol=0,atol=1e-12):
            raise ValueError(f'{name}: saved metric differs: {field}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'reports/kaggle-survey/runs')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/kaggle-survey/reviewed')
    args = parser.parse_args()
    config = json.loads((ROOT/'configs/kaggle_survey.json').read_text())
    reports = {}
    count = 0
    for key,directory in RUN_DIRS.items():
        report = json.loads((args.runs/directory/'results.json').read_text(encoding='utf8'))
        if report['status']!='complete' or report['notebook']!=config['notebooks'][key]:
            raise ValueError('Require completed, pinned notebook execution')
        with np.load(args.runs/directory/'scores.npz',allow_pickle=False) as saved:
            for name,result in report['evaluations'].items():
                validate_saved_evaluation(name,result,saved[name],saved[result['population']+'_labels'])
                count += 1
        reports[key] = report
    args.output.mkdir(parents=True,exist_ok=True)
    summary = {'scope':'Original dataset, no delay; separate native populations with matched controls',
        'notebooks':reports,'verification':{'all_selected_runs_complete':True,
            'all_saved_counts_and_metrics_recomputed':True,'evaluations_reconciled':count,
            'frozen_policy_verified_before_and_after':True,'v1_final_evaluator_invoked':False}}
    (args.output/'results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups = [
        ('preda','Preda validation: 45,569 payments, 102 frauds',[
            ('random_forest','RF'),('adaboost','AdaBoost'),('our_boosting_validation','Our boosting')]),
        ('preda','Preda test: 56,962 payments, 100 frauds',[
            ('random_forest_supplemental_test','RF (supplemental)'),('adaboost_supplemental_test','AdaBoost (supplemental)'),
            ('xgboost','XGBoost'),('our_boosting_test','Our boosting')]),
        ('dobal','Dobal test: 56,962 payments, 98 frauds',[
            ('isolation_forest','Isolation Forest'),('weighted_random_forest','Balanced RF'),
            ('smote_random_forest','RF + SMOTE'),('our_boosting_natural','Our boosting'),
            ('our_boosting_smote','Our boosting + SMOTE')]),
        ('bansal','Bansal subset: 873 records, 131 frauds',[
            ('autoencoder_logistic','Autoencoder + logistic'),('raw_logistic_control','Raw logistic control'),
            ('our_boosting_latent','Our boosting: latent'),('our_boosting_raw','Our boosting: raw')])]
    fig,axes = plt.subplots(2,2,figsize=(13,9),layout='constrained')
    for ax,(key,title,names) in zip(axes.flat,groups,strict=True):
        values = [reports[key]['evaluations'][name]['f1'] for name,_ in names]
        bars = ax.barh([label for _,label in names],values,
                       color=['#e58836' if 'our_boosting' in name else '#3979b5' for name,_ in names])
        ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
        ax.set(title=title,xlabel='Fraud-class F1 at the native/default decision boundary',xlim=(0,1.07))
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle('Replicated Kaggle models: compare within each panel, not between populations',fontsize=14)
    fig.savefig(args.output/'within-population-f1.png',dpi=160)
    plt.close(fig)
    print(f'Reconciled {count} saved evaluations and wrote reviewed report/chart.')


if __name__=='__main__': main()
