"""Reusable character P/R/F1 and aggregate functions; no dataset runner."""
from collections import Counter, defaultdict
from statistics import mean

def character_prf(answer, reference):
    """Character multiset overlap, retaining whitespace/punctuation; results in [0, 1]."""
    overlap = sum((Counter(answer) & Counter(reference)).values())
    precision = overlap / len(answer) if answer else 0.0
    recall = overlap / len(reference) if reference else 0.0
    return {'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0}

def aggregate(records, company_equal=False):
    """Each planned record has answer/reference/company. Failed answers use answer=''."""
    rows = list(records)
    if not rows:
        raise ValueError('No records supplied')
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['company']].append(character_prf(row.get('answer') or '', row['reference']))
    if company_equal:
        scores = [{key: mean(s[key] for s in group) for key in ['precision', 'recall', 'f1']}
                  for group in grouped.values()]
    else:
        scores = [score for group in grouped.values() for score in group]
    return {'n': len(rows), 'companies': len(grouped),
            **{key: mean(score[key] for score in scores) for key in ['precision', 'recall', 'f1']}}

def paired_cluster_interval(differences, cluster_ids, seed=0, repeats=10000):
    """Question-weighted paired delta with cluster resampling; arrays contain valid pairs only."""
    import numpy as np
    if len(differences) != len(cluster_ids) or not len(differences):
        raise ValueError('Nonempty aligned differences and cluster IDs required')
    grouped = defaultdict(list)
    for cluster, delta in zip(cluster_ids, differences):
        grouped[cluster].append(float(delta))
    sums = np.array([sum(group) for group in grouped.values()])
    lengths = np.array([len(group) for group in grouped.values()])
    indices = np.random.default_rng(seed).integers(0, len(grouped), size=(repeats, len(grouped)))
    samples = sums[indices].sum(axis=1) / lengths[indices].sum(axis=1)
    return {'n': len(differences), 'clusters': len(grouped), 'delta': float(sums.sum()/lengths.sum()),
            'low': float(np.quantile(samples, .025)), 'high': float(np.quantile(samples, .975))}
