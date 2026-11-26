"""Cross-fitted rare candidate probability calibration for one fixed submission."""
import numpy as np
import torch


def subset(batch, index):
    return {k: (v[:, index] if k == 'teachers' else v[index]) for k, v in batch.items()}


def probability_features(batch, head):
    x = batch['x'].numpy(); pool = batch['pool'].numpy(); old = batch['old'].numpy()
    context = batch['context'].numpy(); users = batch['users'].numpy(); groups = pool.sum(1)
    relative = np.zeros_like(head); percentile = np.zeros_like(head)
    for i in range(len(x)):
        values = head[i, old[i]]
        relative[i] = (head[i] - values.mean()) / max(values.std(), .001)
        percentile[i] = np.searchsorted(np.sort(values), head[i], side='right') / len(values)
        if i in [0, len(x) - 1]:
            for j in np.flatnonzero(pool[i])[:10]:
                assert abs(percentile[i, j] - np.mean(values <= head[i, j])) < 1e-7
    row, col = np.nonzero(pool)
    features = np.column_stack([x[pool], context[row], old[pool].astype(np.float32), relative[pool], percentile[pool]]).astype(np.float32)
    assert features.shape[1] == 56 and np.isfinite(features).all()
    weight = 1 / groups[row]; weight = weight / weight.mean()
    return features, row, col, weight, users[row]


def quantile_transfer(old_logit, old_score, new_logit):
    x = np.sort(np.asarray(old_logit, dtype=np.float64))
    y = np.sort(np.asarray(old_score, dtype=np.float64))
    keys, start, count = np.unique(x, return_index=True, return_counts=True)
    values = np.add.reduceat(y, start) / count
    got = np.interp(new_logit, keys, values)
    for value, score in zip(new_logit, got):
        j = np.searchsorted(keys, value, side='right')
        if j == 0: expected = values[0]
        elif j == len(keys): expected = values[-1]
        else: expected = values[j - 1] + (value - keys[j - 1]) / (keys[j] - keys[j - 1]) * (values[j] - values[j - 1])
        assert abs(expected - score) < 1e-12
    return got


def insert(logit, users, items, old, reference):
    scores = reference.copy(); added = np.zeros(reference.shape, bool)
    added[users[~old], items[~old]] = True
    for user in range(len(reference)):
        before = (users == user) & old; after = (users == user) & ~old
        scores[user, items[after]] = quantile_transfer(logit[before], reference[user, items[before]], logit[after])
    np.testing.assert_array_equal(scores[~added], reference[~added])
    return scores, added
