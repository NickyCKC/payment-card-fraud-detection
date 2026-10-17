"""Verify saved matched scores and chart the shared original test population."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from scripts.reproduce_kaggle_notebook import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'reports/notebook-reproduction/run')
    args = parser.parse_args()
    report = json.loads((args.run/'results.json').read_text())
    if report['status']!='complete' or len(report['cells'])!=63:
        raise ValueError('All original code cells must have completed')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(9,6),layout='constrained')
    curves = [
        ('smote_full_logistic','author_smote_full_logistic','Notebook logistic: full SMOTE'),
        ('boosting_smote','matched_boosting_smote','Our boosting configuration: same SMOTE matrix'),
        ('boosting_natural','matched_boosting_natural','Our boosting configuration: natural training'),
        ('neural_oversample','author_neural_oversample','Notebook neural network: SMOTE, 20% validation'),
    ]
    with np.load(args.run/'matched_scores.npz',allow_pickle=False) as data:
        labels = data['label']
        for key,result_key,label in curves:
            scores = data[key]
            ap = average_precision_score(labels,scores)
            if not np.isclose(ap,report['evaluations'][result_key]['average_precision'],rtol=0,atol=1e-12):
                raise ValueError('Saved scores do not reproduce recorded AP')
            p,r,_ = precision_recall_curve(labels,scores)
            ax.step(r,p,where='post',linewidth=1.5,label=f'{label} (AP {ap:.3f})')
    ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.02),
           title='Original credit-card dataset: shared 56,961-row test population, no label delay')
    ax.legend(loc='lower left',fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(args.run/'matched-precision-recall.png',dpi=160)
    plt.close(fig)
    print('Saved score AP verified; wrote matched-precision-recall.png.')


if __name__=='__main__': main()
