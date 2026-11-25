"""Past-prefix PCTM evidence and three features, enabled only for support1..5.

Independent float64 implementation of PCTM's count/evidence/history equations.
Reference: Spotify sequential-capacity-probes, commit
705710f78abd613cd8ee139f7435d813eef2f8ab, Apache-2.0.
https://github.com/spotify-research/sequential-capacity-probes
"""
import gc, json
from pathlib import Path
import numpy as np
import torch
from scipy import sparse
from .future_rare_refit import stage_entries
from .ensemble import transform
from .data import sha256
from .io_utils import dump


def counts(histories, n, window):
    out = sparse.csr_matrix((n, n), dtype=np.float64)
    for distance in range(1, window + 1):
        pairs = [(v[:-distance], v[distance:]) for v in histories if len(v) > distance]
        if not pairs: break
        a = np.concatenate([v[0] for v in pairs]); b = np.concatenate([v[1] for v in pairs])
        out += sparse.coo_matrix((np.full(len(a), 1. / distance), (a, b)), shape=(n, n)).tocsr()
    out.sort_indices(); return out


def weights(length, c):
    age = np.arange(length, dtype=float); k = min(c['head'], length); w = np.zeros(length)
    z = c['history_decay'] ** age[:k]; w[:k] = c['recent_mass'] * z / z.sum()
    if length > k: w[k:] = (1 - c['recent_mass']) / (length - k)
    return w / w.sum()


def history(histories, n, c):
    row, col, values = [], [], []
    for u, v in enumerate(histories):
        v = v[-c['history_cap']:][::-1]; row.extend([u] * len(v)); col.extend(v); values.extend(weights(len(v), c))
    return sparse.csr_matrix((values, (row, col)), shape=(len(histories), n), dtype=np.float64)


def feature_values(scores, x, users, items):
    eligible = (x == 0) & x.any(0)[None]; ranks = [transform(s, eligible, 'rrf') for s in scores]
    s = np.mean(scores, 0); count = eligible.sum(1, keepdims=True); mean = (s * eligible).sum(1, keepdims=True) / count
    center = (s - mean) * eligible; std = np.sqrt((center ** 2).sum(1, keepdims=True) / count).clip(.001)
    return np.stack([np.mean(ranks, 0)[users, items], (center / std)[users, items], np.abs(ranks[0] - ranks[1])[users, items]], 1).astype(np.float32)


def prepare(data, c, full, q, stage):
    rows, pops, checks, inputs = [], [], [], []
    for name, serving, ctx, original in stage_entries(data, c, full):
        folder = stage / name; folder.mkdir(); users, items = original['users'], original['items']
        active = np.flatnonzero(ctx.active); mapping = np.full(data.shape[1], -1, int); mapping[active] = np.arange(len(active))
        h = [mapping[v] for v in ctx.histories]; n = len(active); scores = []
        for teacher in c['teachers']:
            config = teacher['config']; co = counts(h, n, config['window']); ev = co.copy(); ev.data = np.log1p(ev.data / teacher['pseudo'])
            pop = np.bincount(np.concatenate(h), minlength=n).astype(float); lp = np.log((pop + 1) / (pop.sum() + n))
            hist = history(h, n, config); values = (hist @ ev).toarray() + teacher['boost'] * lp[None]
            path = folder / (teacher['name'] + '.npz'); sparse.save_npz(path, ev); np.savez_compressed(folder / (teacher['name'] + '_state.npz'), active=active, log_popularity=lp)
            np.testing.assert_array_equal(values, (hist @ sparse.load_npz(path)).toarray() + teacher['boost'] * lp[None])
            np.testing.assert_allclose(values[:3], hist[:3].toarray() @ ev.toarray() + teacher['boost'] * lp[None], atol=1e-11, rtol=1e-11)
            score = np.zeros(data.shape, np.float32); score[:, active] = values; scores.append(score)
        raw = feature_values(scores, ctx.x, users, items); pop = ctx.x.sum(0)[items]
        if name != 'serving':
            path = Path(c['feature_reference']) / name / 'features.npz'; proof = Path(c['feature_reference']) / name / 'preparation.json'; ck = json.loads(proof.read_text())
            assert ck['status'] == 'passed' and sha256(path) == ck['feature_sha256']; inputs.extend([path, proof])
            with np.load(path) as z:
                for k, v in [('raw', raw), ('pop', pop), ('users', users), ('items', items)]: np.testing.assert_array_equal(v, z[k])
        if serving:
            outer = raw; outerpop = pop; np.testing.assert_array_equal(users, q['outer_users']); np.testing.assert_array_equal(items, q['outer_items'])
        else: rows.append(raw); pops.append(pop)
        np.savez_compressed(folder / 'features.npz', raw=raw, pop=pop, users=users, items=items)
        check = dict(fold=name, serving=serving, fit_interactions=len(ctx.data.train_rows), fit_rows_sha256=__import__('hashlib').sha256(ctx.data.train_rows.astype('<i8').tobytes()).hexdigest(), checkpoint_exact=True, independent_dense_dot=True, validation_features_exact=name != 'serving')
        checks.append(check); print('PCTM', full, name, flush=True); del co, ev, hist, values, scores, score; gc.collect()
    raw = np.concatenate(rows); pop = np.concatenate(pops); mean = raw.mean(0); std = raw.std(0).clip(1e-8)
    a = np.clip((raw - mean) / std, -10, 10) * ((pop >= 1) & (pop <= 5))[:, None]
    b = np.clip((outer - mean) / std, -10, 10) * ((outerpop >= 1) & (outerpop <= 5))[:, None]
    def packed(v, mask):
        out = torch.zeros((*mask.shape, 3), device='cuda'); out[mask] = torch.tensor(v, device='cuda'); return out
    q['train'] = torch.cat([q['train'], packed(a, q['mask'])], -1); q['outer'] = torch.cat([q['outer'], packed(b, q['outer_mask'])], -1)
    if not full:
        old = json.loads((Path(c['ranker_reference']) / 'pctm_rare_ce/feature_proof.json').read_text())
        np.testing.assert_array_equal(mean, old['mean']); np.testing.assert_array_equal(std, old['std'])
    dump(stage / 'feature_audit.json', dict(status='passed', mean=mean.tolist(), std=std.tolist(), checks=checks, normalization_from_historical_only=True, support_gate='1..5'))
    return inputs
