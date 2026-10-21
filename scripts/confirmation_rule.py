"""Exact validation search for monotone CatBoost gates around a fixed forest decision."""
# SPDX-License-Identifier: GPL-3.0-only
import math
import numpy as np


def flags(forest_scores, cat_scores, rule):
    forest, cat = np.asarray(forest_scores, dtype=float), np.asarray(cat_scores, dtype=float)
    if forest.ndim != 1 or forest.shape != cat.shape or not np.isfinite(forest).all() or not np.isfinite(cat).all():
        raise ValueError('Require aligned finite score vectors')
    original = np.zeros(len(forest), dtype=bool) if rule['forest_threshold'] is None else forest >= rule['forest_threshold']
    if rule['kind'] == 'baseline':
        return original
    confirm = math.inf if rule['confirm_threshold'] is None else rule['confirm_threshold']
    rescue = math.inf if rule['rescue_threshold'] is None else rule['rescue_threshold']
    if confirm > rescue:
        raise ValueError('Confirmation threshold must not exceed rescue threshold')
    return (original & (cat >= confirm)) | (~original & (cat >= rescue))


def counts(labels, predicted):
    y, p = np.asarray(labels), np.asarray(predicted)
    return int(np.sum((y == 1) & p)), int(np.sum((y == 0) & p))


def calibrate(labels, forest_scores, cat_scores, forest_threshold, target, dominance=False):
    y, forest, cat = np.asarray(labels), np.asarray(forest_scores, dtype=float), np.asarray(cat_scores, dtype=float)
    if (y.ndim != 1 or forest.shape != y.shape or cat.shape != y.shape or set(np.unique(y)) != {0, 1} or
            not np.isfinite(forest).all() or not np.isfinite(cat).all() or
            np.any((cat < 0) | (cat > 1)) or np.any((forest < 0) | (forest > 1)) or
            not np.isfinite(target) or not 0 <= target <= 1):
        raise ValueError('Require binary labels, probability scores and a valid FPR ceiling')
    original = np.zeros(len(y), dtype=bool) if forest_threshold is None else forest >= forest_threshold
    base_tp, base_fp = counts(y, original)
    budget = math.floor(target * int(np.sum(y == 0)))
    if dominance:
        budget = min(budget, base_fp)
    order = np.argsort(-cat, kind='stable')
    s, ordered_y, group = cat[order], y[order], original[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    thresholds = np.r_[math.inf, s[ends]]

    def frontier(mask):
        tp = np.r_[0, np.cumsum((ordered_y == 1) & mask)[ends]]
        fp = np.r_[0, np.cumsum((ordered_y == 0) & mask)[ends]]
        compressed = {}
        for threshold, positives, negatives in zip(thresholds, tp, fp):
            if negatives > budget:
                break
            key = int(positives), int(negatives)
            if key not in compressed:
                compressed[key] = {'tp': key[0], 'fp': key[1], 'high': float(threshold), 'low': float(threshold)}
            else:
                compressed[key]['low'] = float(threshold)
        return list(compressed.values())

    best = None
    for confirm in frontier(group):
        for rescue in frontier(~group):
            tp, fp = confirm['tp'] + rescue['tp'], confirm['fp'] + rescue['fp']
            if fp > budget or confirm['low'] > rescue['high'] or (dominance and tp < base_tp):
                continue
            confirmation = min(confirm['high'], rescue['high'])
            rank = (-tp, fp, -rescue['high'], -confirmation)
            if best is None or rank < best[0]:
                best = rank, confirmation, rescue['high'], tp, fp
    if best is None:
        raise ValueError('No feasible monotone rule')
    _, confirm, rescue, tp, fp = best
    rule = {'kind': 'gated', 'forest_threshold': forest_threshold,
        'confirm_threshold': None if math.isinf(confirm) else confirm,
        'rescue_threshold': None if math.isinf(rescue) else rescue}
    if dominance and tp == base_tp and fp == base_fp:
        rule = {'kind': 'baseline', 'forest_threshold': forest_threshold,
            'confirm_threshold': None, 'rescue_threshold': None}
    measured = counts(y, flags(forest, cat, rule))
    if measured != (tp, fp):
        raise ValueError('Compressed frontier does not reproduce exact decisions')
    return {**rule, 'validation_tp': tp, 'validation_fp': fp, 'allowed_validation_fp': budget,
        'target_false_positive_rate': target, 'dominance_required': dominance}
