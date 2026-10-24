"""Assess compatible unseen data with frozen models; reject missing provenance or reused feature rows."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from scripts import ensemble_candidate as scoring


def row_keys(frame):
    # Exclude Time so changing the clock alone cannot make old feature rows look unseen.
    matrix = frame[[c for c in scoring.INPUT_COLUMNS if c!='Time']].to_numpy(dtype=np.float64,copy=True)
    matrix[matrix==0] = 0  # Canonicalize signed zero.
    return {hashlib.sha256(row.tobytes()).digest() for row in matrix}


def check_dataset(frame, reference, provenance):
    required = ['same_original_pca_mapping','compatible_original_time_origin','independent_unseen_collection']
    if any(provenance.get(k) is not True for k in required):
        raise ValueError('Provider evidence for compatible PCA, clock origin and independent collection is required')
    for key in ['dataset_url','pca_mapping_evidence_url']:
        if not isinstance(provenance.get(key),str) or not provenance[key].startswith('https://'):
            raise ValueError('Provide public source and feature-mapping evidence URLs for manual review')
    if not isinstance(provenance.get('license'),str) or not provenance['license'].strip():
        raise ValueError('Document the dataset license')
    if set(frame.columns)!=set(scoring.INPUT_COLUMNS+['Class']) or len(frame)<2:
        raise ValueError('Require exactly Time, V1 through V28, Amount and Class, with both classes')
    if any(pd.api.types.is_bool_dtype(frame[c]) for c in frame.columns):
        raise ValueError('Boolean feature values or labels are not accepted')
    values = frame[scoring.INPUT_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values[:,0]<0) or np.any(values[:,-1]<0):
        raise ValueError('Require finite features and nonnegative Time and Amount')
    if set(frame.Class.unique()) != {0,1}:
        raise ValueError('Require binary labels with both genuine and fraudulent payments')
    if not frame.Time.is_monotonic_increasing or frame.Time.min() <= reference.Time.max():
        raise ValueError('Fresh payments must be chronological and later on the same original clock')
    overlap = len(row_keys(frame) & row_keys(reference))
    if overlap:
        raise ValueError(f'{overlap} feature patterns overlap the explored original data; time-shifted copies are not fresh validation')
    return {'rows':len(frame),'overlapping_non_time_feature_patterns':0,
        'strictly_later_original_clock':True,'provenance_claims_machine_verified':False}


def wilson(successes, count):
    z=1.959963984540054
    p=successes/count
    center=(p+z*z/(2*count))/(1+z*z/count)
    radius=z*np.sqrt(p*(1-p)/count+z*z/(4*count*count))/(1+z*z/count)
    return [float(center-radius),float(center+radius)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv',type=Path,required=True)
    parser.add_argument('--provenance',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=scoring.ROOT/'reports/fresh-ensemble-assessment.json')
    args=parser.parse_args()
    reference_path=scoring.ROOT/'data/external/creditcard.csv'
    if scoring.digest(reference_path)!='76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89':
        raise ValueError('Reference data differs from the explored original collection')
    reference=pd.read_csv(reference_path)
    frame=pd.read_csv(args.csv)
    provenance=json.loads(args.provenance.read_text(encoding='utf-8'))
    checks=check_dataset(frame,reference,provenance)
    candidate=scoring.load_ensemble()
    predictions=[]
    for start in range(0,len(frame),1024):
        rows=frame.iloc[start:start+1024][scoring.INPUT_COLUMNS].to_dict(orient='records')
        predictions.extend(r['decision']=='review' for r in candidate.score(rows))
    tn,fp,fn,tp=map(int,confusion_matrix(frame.Class,predictions,labels=[0,1]).ravel())
    output={'scope':'Fixed retained-ensemble assessment; provider provenance requires manual review',
        'dataset_sha256':scoring.digest(args.csv),'provenance':provenance,'checks':checks,
        'policy_sha256':scoring.digest(scoring.ROOT/scoring.POLICY),'counts':{'tp':tp,'fp':fp,'fn':fn,'tn':tn},
        'recall':tp/(tp+fn),'precision':tp/(tp+fp) if tp+fp else None,'f1':2*tp/(2*tp+fp+fn),
        'false_positive_rate':fp/(fp+tn),
        'recall_wilson95':wilson(tp,tp+fn),'fpr_wilson95':wilson(fp,fp+tn),
        'observed_fpr_within_0_1_percent':fp/(fp+tn)<=.001,
        'thresholds_changed':False,'source_code_sha256':scoring.digest(Path(__file__))}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(output),flush=True)


if __name__=='__main__':
    main()
