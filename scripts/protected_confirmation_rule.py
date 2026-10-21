"""Validation-only monotone confirmation/rescue with an unconditional strong-forest branch."""
# SPDX-License-Identifier: GPL-3.0-only
import math
import numpy as np
from scripts.confirmation_rule import counts


def flags(forest_scores, cat_scores, rule):
    forest, cat = np.asarray(forest_scores, dtype=float), np.asarray(cat_scores, dtype=float)
    if forest.ndim != 1 or forest.shape != cat.shape or not np.isfinite(forest).all() or not np.isfinite(cat).all():
        raise ValueError('Require aligned finite score vectors')
    original = np.zeros(len(forest), dtype=bool) if rule['forest_threshold'] is None else forest >= rule['forest_threshold']
    if rule['kind'] == 'baseline':
        return original
    protected = np.zeros(len(forest), dtype=bool) if rule['protected_threshold'] is None else forest >= rule['protected_threshold']
    confirm = math.inf if rule['confirm_threshold'] is None else rule['confirm_threshold']
    rescue = math.inf if rule['rescue_threshold'] is None else rule['rescue_threshold']
    if confirm > rescue or np.any(protected & ~original):
        raise ValueError('Protection must be inside original alerts; confirmation must not exceed rescue')
    return protected | (original & (cat >= confirm)) | (~original & (cat >= rescue))


def calibrate(labels, forest_scores, cat_scores, forest_threshold, target, dominance=False):
    y, forest, cat = np.asarray(labels), np.asarray(forest_scores, dtype=float), np.asarray(cat_scores, dtype=float)
    if (y.ndim != 1 or forest.shape != y.shape or cat.shape != y.shape or set(np.unique(y)) != {0, 1}
            or not np.isfinite(forest).all() or not np.isfinite(cat).all()
            or np.any((forest < 0) | (forest > 1)) or np.any((cat < 0) | (cat > 1))
            or not np.isfinite(target) or not 0 <= target <= 1):
        raise ValueError('Require binary labels, probability scores and a valid FPR ceiling')
    original = np.zeros(len(y), dtype=bool) if forest_threshold is None else forest >= forest_threshold
    # Choose the lowest observed score above every validation genuine score, within the original alerts.
    eligible = forest[original & (forest > np.max(forest[y == 0]))]
    protected_threshold = float(np.min(eligible)) if len(eligible) else None
    protected = np.zeros(len(y), dtype=bool) if protected_threshold is None else forest >= protected_threshold
    strong_tp, strong_fp = counts(y, protected)
    base_tp, base_fp = counts(y, original)
    budget = math.floor(target * int(np.sum(y == 0)))
    if dominance:
        budget = min(budget, base_fp)
    order = np.argsort(-cat, kind='stable')
    s, ordered_y = cat[order], y[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    thresholds = np.r_[math.inf, s[ends]]

    def frontier(mask):
        mask = mask[order]
        tp = np.r_[0, np.cumsum((ordered_y == 1) & mask)[ends]]
        fp = np.r_[0, np.cumsum((ordered_y == 0) & mask)[ends]]
        compressed = {}
        for threshold, positives, negatives in zip(thresholds, tp, fp):
            if negatives + strong_fp > budget:
                break
            key = int(positives), int(negatives)
            if key not in compressed:
                compressed[key] = {'tp': key[0], 'fp': key[1], 'high': float(threshold), 'low': float(threshold)}
            else:
                compressed[key]['low'] = float(threshold)
        return list(compressed.values())

    best = None
    for confirm in frontier(original & ~protected):
        for rescue in frontier(~original & ~protected):
            tp, fp = strong_tp + confirm['tp'] + rescue['tp'], strong_fp + confirm['fp'] + rescue['fp']
            if fp > budget or confirm['low'] > rescue['high'] or (dominance and tp < base_tp):
                continue
            confirmation = min(confirm['high'], rescue['high'])
            rank = (-tp, fp, -rescue['high'], -confirmation)
            if best is None or rank < best[0]:
                best = rank, confirmation, rescue['high'], tp, fp
    if best is None:
        raise ValueError('No feasible protected monotone rule')
    _, confirm, rescue, tp, fp = best
    rule = {'kind': 'protected_gated', 'forest_threshold': forest_threshold, 'protected_threshold': protected_threshold,
        'confirm_threshold': None if math.isinf(confirm) else confirm,
        'rescue_threshold': None if math.isinf(rescue) else rescue}
    if dominance and tp == base_tp and fp == base_fp:
        rule['kind'] = 'baseline'
    if counts(y, flags(forest, cat, rule)) != (tp, fp):
        raise ValueError('Compressed frontier does not reproduce exact decisions')
    return {**rule, 'validation_tp': tp, 'validation_fp': fp, 'protected_validation_tp': strong_tp,
        'protected_validation_fp': strong_fp, 'allowed_validation_fp': budget,
        'target_false_positive_rate': target, 'dominance_required': dominance}
