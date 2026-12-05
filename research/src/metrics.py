"""All scores are larger for spoof/fake. EER uses ROC interpolation."""
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_fscore_support, accuracy_score


def eer(y_fake, spoof_scores):
    """ROC-interpolated EER; return a finite dev threshold even for tied scores.

    If all scores are tied, interpolated EER exists (e.g., 50%) but a single
    threshold cannot achieve that EER; choose the finite nearest ROC threshold.
    """
    y = np.asarray(y_fake).astype(int)
    s = np.asarray(spoof_scores, dtype=float)
    if not np.isfinite(s).all():
        n_bad = int((~np.isfinite(s)).sum())
        raise ValueError(f'EER requires finite scores; found {n_bad}/{len(s)} NaN/Inf scores. '
                         'Do not replace them with zeros; inspect model numerical stability.')
    if len(np.unique(y)) < 2:
        return float('nan'), float('nan')
    fpr, tpr, thresholds = roc_curve(y, s, pos_label=1, drop_intermediate=False)
    fnr = 1 - tpr
    delta = fpr - fnr
    cross = int(np.where(delta >= 0)[0][0])
    before = max(0, cross-1)
    d0, d1 = delta[before], delta[cross]
    frac = -d0/(d1-d0) if d1 != d0 else 0.0
    value = fpr[before] + frac * (fpr[cross]-fpr[before])
    t0, t1 = thresholds[before], thresholds[cross]
    if np.isfinite(t0) and np.isfinite(t1):
        threshold = t0 + frac * (t1-t0)
    else:
        threshold = t1 if np.isfinite(t1) else np.nextafter(np.max(s), np.inf)
    return float(value), float(threshold)


def score_summary(y_fake, spoof_scores, threshold=None):
    y = np.asarray(y_fake).astype(int)
    scores = np.asarray(spoof_scores)
    e, eer_thr = eer(y, scores)
    if threshold is None:
        threshold = eer_thr
    result = {'n': len(y), 'n_bonafide': int(sum(y == 0)),
              'n_spoof': int(sum(y == 1)), 'eer_pct': e * 100,
              'eer_threshold': eer_thr, 'decision_threshold': float(threshold)}
    if len(np.unique(y)) < 2 or not np.isfinite(threshold):
        result.update(auc=float('nan'), f1=float('nan'), accuracy=float('nan'),
                      precision=float('nan'), recall=float('nan'))
        return result
    pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
    result.update(auc=float(roc_auc_score(y, scores)), f1=float(f1),
                  accuracy=float(accuracy_score(y, pred)), precision=float(precision),
                  recall=float(recall))
    return result
