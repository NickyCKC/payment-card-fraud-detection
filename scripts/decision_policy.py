"""Integrity checks and simulated approve/review decisions for policy v1."""
# SPDX-License-Identifier: GPL-3.0-only
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    path = Path(path)
    content = path.read_bytes()
    if path.suffix in {'.py','.json','.txt'}:
        content = content.replace(b'\r\n',b'\n')
    return hashlib.sha256(content).hexdigest()


def versions():
    return {'python':platform.python_version(),'numpy':np.__version__,
            'pandas':pd.__version__,'scikit_learn':sklearn.__version__}


def decisions(scores, threshold):
    values = np.asarray(scores,dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or ((values < 0)|(values > 1)).any():
        raise ValueError('Policy v1 requires finite classifier scores between zero and one')
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Invalid frozen threshold')
    return np.where(values >= threshold,'review','approve')


def verify_policy(root=ROOT):
    policy = json.loads((root/'configs/policy_v1.json').read_text(encoding='utf-8'))
    if policy['policy_version'] != 1 or policy['comparison'] != '>=':
        raise ValueError('Unsupported policy')
    if policy['versions'] != versions():
        raise ValueError('Runtime versions differ from the frozen environment')
    for relative, expected in policy['files_sha256'].items():
        path = (root/relative).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != expected:
            raise ValueError(f'Frozen artifact changed: {relative}')
    decisions([0.,1.],policy['threshold'])
    return policy


def claim_assessment(path, policy_sha256):
    """An exclusive local marker prevents accidental repeated assessments."""
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as output:
        json.dump({'policy_sha256':policy_sha256,'status':'started'},output,indent=2)
        output.write('\n')
