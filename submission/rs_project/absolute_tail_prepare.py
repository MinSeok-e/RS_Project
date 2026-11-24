"""Build past-only rare-candidate features and excluded-query teacher targets."""
import gc, hashlib, json
from pathlib import Path
import numpy as np
import torch
from .absolute_tail import evidence, pack
from .rare_candidate import features, signals, top_mask, rr
from .ensemble import transform
from .common import weighted_history
from .context_models import descriptors
from .future_rare_refit import stage_entries, original_model
from .oof_rating_refit import load_inputs, teacher_for
from .data import sha256
from .io_utils import dump


def prepare(data, config, full, stage):
    q, qp = load_inputs(config, full)
    inputs = [qp]
    teachers, outerteachers, proofs = [], [], []
    for seed in config['seeds']:
        t, paths, proof = teacher_for(config, q, full, seed)
        inputs.extend(paths)
        teachers.append(t.cpu().numpy())
        proofs.append(proof)
        m, path = original_model(config, full, seed, data.shape[0])
        inputs.append(path)
        with torch.no_grad():
            outerteachers.append(m(q['outer'], q['outer_mask'], torch.arange(610, device='cuda'), q['outer_context']).cpu().numpy())
        del m, t
    masks, omask = q['mask'].cpu().numpy(), q['outer_mask'].cpu().numpy()
    originaltruth = q['truth'].cpu().numpy()
    del q
    gc.collect(); torch.cuda.empty_cache()
    prior_audit = Path('report/round48/preparation_audit.json')
    inputs.append(prior_audit)
    previous = json.loads(prior_audit.read_text())
    rows, checks = [], []
    offset = 0
    for name, serving, ctx, original in stage_entries(data, config, full):
        ou, oi = original['users'], original['items']
        inputs.append(Path(config['full_feature_cache']) / 'full_features.npz' if name == 'serving' else Path(config['historical_features']) / (name + '.npz'))
        old = np.zeros(data.shape, bool); old[ou, oi] = True
        np.testing.assert_array_equal(np.column_stack(np.nonzero(old)), np.column_stack([ou, oi]))
        pop = ctx.x.sum(0)
        tail = ~ctx.seen & ctx.active[None] & (pop[None] <= 5)
        scores = evidence(ctx)
        added = old | top_mask(scores['absolute'], tail & ~old & (scores['absolute'] > 0), config['added_candidates'])
        us, it = np.nonzero(added)
        past_hash = hashlib.sha256(ctx.data.train_rows.astype('<i8').tobytes()).hexdigest()
        if name != 'serving':
            path = Path('report/round48') / (name + '_signals.npz'); inputs.append(path)
            ck = next(v for v in previous['checks'] if v['fold'] == name)
            assert ck['past_hash'] == past_hash and ck['signals_sha256'] == sha256(path)
            with np.load(path) as z: sig = {k: z[k] for k in z.files}
        else:
            x = torch.tensor(ctx.x, device='cuda', dtype=torch.float64)
            recent = torch.tensor(weighted_history(ctx, half_life=20), device='cuda', dtype=torch.float64)
            with torch.no_grad(): sig = signals(x, recent)
            del x, recent
            np.savez_compressed(stage / 'serving_signals.npz', **sig)
        feat, names = features(ctx, sig, us, it)
        extra = []; eligible = ~ctx.seen & ctx.active[None]
        for kind, s in scores.items():
            for label, value in [('raw', s), ('z', transform(s, eligible, 'zscore')), ('rrf', rr(s, eligible)), ('tailrrf', rr(s, tail))]:
                extra.append(value[us, it]); names.append(kind + '_' + label)
        feat = np.column_stack([feat, *extra]).astype(np.float32)
        assert feat.shape[1] == 34 and np.isfinite(feat).all()
        ts = []; mask = omask if serving else masks[offset:offset + 610]
        for i in range(4):
            teacher = outerteachers[i] if serving else teachers[i][offset:offset + 610]
            center = (teacher * mask).sum(1, keepdims=True) / mask.sum(1, keepdims=True)
            teacher = (teacher - center).astype(np.float32)
            dense = np.zeros(data.shape, np.float32); dense[ou, oi] = teacher[mask]
            ts.append(dense[us, it])
        truth = np.zeros(data.shape, bool); future = []
        if not serving:
            for u, history in enumerate(ctx.histories):
                ix = ctx.data.valid_rows[ctx.data.users[ctx.data.valid_rows] == u]
                if name != 'outer': ix = ix[:int(np.ceil(len(history) * .25))]
                future.extend(ix); truth[u, data.items[ix]] = True
            if not full: assert not np.intersect1d(future, data.valid_rows).size
            np.testing.assert_array_equal(truth[ou, oi], originaltruth[offset:offset + 610][mask])
            offset += 610
        assert not (truth & ctx.seen).any() and not (added & ctx.seen).any()
        row = dict(features=feat, old=old[us, it], truth=truth[us, it].astype(np.float32), teachers=np.stack(ts), pop=pop[it], users=us, items=it, groups=added.sum(1), context=descriptors(ctx))
        if not full:
            prior = Path('report/round278') / (name + '_rows.npz'); inputs.append(prior)
            with np.load(prior) as z:
                for k, v in row.items(): np.testing.assert_array_equal(v, z[k], err_msg=name + '/' + k)
            with np.load(Path('report/round278') / (name + '_scores.npz')) as z:
                for k, v in scores.items(): np.testing.assert_array_equal(v, z[k])
        np.savez_compressed(stage / (name + '_rows.npz'), **row)
        np.savez_compressed(stage / (name + '_scores.npz'), **scores)
        if serving: outerrow = row
        else: rows.append(row)
        checks.append(dict(fold=name, past_rows=len(ctx.data.train_rows), past_hash=past_hash, target_rows=len(future), old_candidates=int(old.sum()), expanded_candidates=int(added.sum()), features_exact=not full))
        print('PREPARED', full, checks[-1], flush=True)
        del scores, sig; gc.collect(); torch.cuda.empty_cache()
    assert offset == (3660 if full else 3050)
    raw = np.concatenate([r['features'] for r in rows]); mean = raw.mean(0); std = raw.std(0).clip(.001)
    cx = np.concatenate([r['context'] for r in rows]); cm = cx.mean(0); cs = cx.std(0).clip(.001)
    a = pack(rows, mean, std, cm, cs); b = pack([outerrow], mean, std, cm, cs)
    xx = a['x'][a['old']].double().cuda()
    phi = torch.cat([torch.ones(len(xx), 1, device='cuda', dtype=torch.float64), xx, xx.square().clamp_max(16) / 4], 1)
    gram = phi.T @ phi + torch.eye(phi.shape[1], device='cuda', dtype=phi.dtype)
    initial = []
    for i in range(4):
        y = a['teachers'][i][a['old']].double().cuda()
        initial.append(torch.linalg.solve(gram, phi.T @ y).float().cpu())
    result = dict(train=a, outer=b, init=torch.stack(initial), mean=mean, std=std, context_mean=cm, context_std=cs, shape=data.shape, feature_names=names)
    if not full:
        path = Path('report/round278/prepared.pt'); inputs.append(path)
        prior = torch.load(path, map_location='cpu', weights_only=False)
        for k in ['init', 'mean', 'std', 'context_mean', 'context_std']: np.testing.assert_array_equal(result[k], prior[k])
        for name in ['train', 'outer']:
            for k, v in result[name].items(): torch.testing.assert_close(v, prior[name]['pools'][2] if k == 'pool' else prior[name][k], atol=0, rtol=0)
        del prior
    torch.save(result, stage / 'prepared.pt')
    dump(stage / 'preparation_audit.json', dict(status='passed', historical_queries=offset, checks=checks, teacher_proofs=proofs, normalization_from_history_only=True, validation_exact=not full, prepared_sha256=sha256(stage / 'prepared.pt')))
    return result, inputs
