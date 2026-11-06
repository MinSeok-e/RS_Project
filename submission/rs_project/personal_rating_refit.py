"""Fixed full-data refit for the selected personal-linear/rating ensemble.

Former validation labels are legitimate training labels only in this final run.
All reports of validation quality refer to the separate pre-refit checkpoints.
"""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .data import load_data, sha256
from .rerank import context, inner_context
from .submission_bases import full_context
from .ensemble import transform
from .evaluation import topk, write_submission
from .neural_ranker import pack, ranking_loss
from .mixture_ranker import MixtureQueryRanker
from .cross_ranker import CrossQueryRanker
from .rare_ranking import frequency_ranking_loss
from .query_tabular import TabularQueryRanker, fit_preprocessing, member_loss
from .personal_linear_stack import PersonalLinearStack
from .query_stacking import user_folds, fold_normalizer, prediction_features
from .rating_targets import weighted_member_ce
from .future_linear_fit import fit_teacher, views
from .io_utils import dump


def arrays(path):
    with np.load(path) as f:
        return {k: f[k].copy() for k in f.files}


def serving(data, project, c):
    path = project / c['serving_features']
    assert sha256(path) == c['serving_features_sha256']
    complete = json.loads((path.parent / 'complete.json').read_text())
    assert complete['data_hashes'] == data.hashes
    assert complete['fit_interactions'] == len(data.users) and not complete['verification']
    a = arrays(path)
    assert 'labels' not in a
    seen = data.matrix(np.arange(len(data.users)), dtype=bool)
    assert not seen[a['users'], a['items']].any()
    return a


def historical(data, root, include_last=True):
    meta = json.loads((root / 'features.json').read_text())
    assert not meta['smoke'] and meta['data_hashes'] == data.hashes
    rows, counts, checks = [], [], []
    for e in meta['checks']:
        name = e['fold']
        if name == 'outer' and not include_last:
            continue
        ctx = context(data, data.train_rows, data.valid_rows) if name == 'outer' else inner_context(data, e['fraction'])
        assert hashlib.sha256(ctx.data.train_rows.astype('<i8').tobytes()).hexdigest() == e['past_rows_sha256']
        assert not np.intersect1d(ctx.data.train_rows, ctx.data.valid_rows).size
        assert not np.intersect1d(ctx.data.train_rows, data.valid_rows).size
        path = root / (name + '.npz')
        a = arrays(path)
        assert np.array_equal(a['users'], np.repeat(np.arange(data.shape[0]), a['groups']))
        assert not ctx.seen[a['users'], a['items']].any()
        ratings = np.zeros(data.shape, np.float32)
        count = []
        for u, history in enumerate(ctx.histories):
            future = ctx.data.valid_rows[data.users[ctx.data.valid_rows] == u]
            if name != 'outer' and 'future_policy' in meta:
                future = future[:int(np.ceil(len(history) * .25))]
            ratings[u, data.items[future]] = data.ratings[future]
            count.append(len(future))
        target = ratings[a['users'], a['items']]
        if name == 'outer':
            assert 'labels' not in a
        else:
            assert e['outer_label_overlap'] == 0
            np.testing.assert_array_equal(a['labels'], target > 0)
        a.update(labels=(target > 0).astype(np.float32), ratings=target)
        rows.append(a)
        counts.extend(count)
        checks.append(dict(fold=name, path=str(path.resolve()), sha256=sha256(path), queries=len(count), positives=int((target > 0).sum())))
    flat = {k: np.concatenate([a[k] for a in rows]) for k in ['features', 'labels', 'ratings', 'groups']}
    flat.update(names=meta['feature_names'], users=np.tile(np.arange(data.shape[0]), len(rows)), counts=np.asarray(counts), checks=checks)
    return flat


def prepare(flat, full):
    mean, std, knots = fit_preprocessing(flat['features'], bins=4)
    train, truth, mask = pack(flat['features'], flat['labels'], flat['groups'], int(flat['groups'].max()), mean, std)
    outer, _, omask = pack(full['features'], None, full['groups'], int(full['groups'].max()), mean, std)
    discounts = np.cumsum(1 / np.log2(np.arange(2, 22)))
    assert (flat['counts'] > 0).all()
    idcg = torch.as_tensor(discounts[np.minimum(flat['counts'], 20) - 1], device='cuda', dtype=torch.float32)
    return dict(train=train, truth=truth, mask=mask, outer=outer, outer_mask=omask,
                idcg=idcg, mean=mean, std=std, knots=knots, query_users=flat['users'])


def infer(model, x, mask, mean=0., std=1., users=None):
    model.eval()
    with torch.no_grad():
        return torch.cat([model((x[j:j+32]-mean)/std, mask[j:j+32], users[j:j+32]) if users is not None
                          else model((x[j:j+32]-mean)/std, mask[j:j+32])
                          for j in range(0, len(x), 32)]).cpu().numpy()


def score_matrix(pred, full, mask, shape):
    score = np.full(shape, -1e6, np.float32)
    score[full['users'], full['items']] = pred[mask.cpu().numpy()]
    assert np.isfinite(score).all()
    return score


def train_personal(flat, full, shape, c, epochs, out):
    q = prepare(flat, full)
    torch.manual_seed(c['seed'])
    model = PersonalLinearStack(shape[0], q['train'].shape[-1]).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=c['personal_lr'])
    users = torch.as_tensor(flat['users'], device='cuda')
    for epoch in range(1, epochs + 1):
        model.train()
        loss = ranking_loss(model(q['train'], q['mask'], users), q['truth'], q['mask'], q['idcg'], 'list_ce') + model.penalty(c['user_penalty'])
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        if epoch % 100 == 0 or epoch == epochs:
            print('PERSONAL', out.name, epoch, loss.item(), flush=True)
    pred = infer(model, q['outer'], q['outer_mask'], users=torch.arange(shape[0], device='cuda'))
    np.save(out.with_suffix('.npy'), score_matrix(pred, full, q['outer_mask'], shape))
    torch.save(dict(state_dict=model.cpu().state_dict(), mean=q['mean'], std=q['std'], config=c, epochs=epochs), out.with_suffix('.pt'))
    del model, optimizer, q; torch.cuda.empty_cache()


def linear_stage(data, project, c, out):
    meta = json.loads((project / c['linear_features'] / 'features.json').read_text())
    teacher = meta['teacher_config']; epochs = meta['fixed_epochs']
    assert epochs == 395 and teacher['half_life'] == 10
    ctx = full_context(data)
    weight, active = fit_teacher(ctx, teacher, epochs, c['seed'])
    torch.save(dict(weight=weight, active=active, config=teacher, epochs=epochs), out / 'teacher.pt')
    full = serving(data, project, c)
    added, names = [], []
    for name, score in views(ctx, weight, active, teacher['half_life'], teacher).items():
        for suffix, value in [('raw', score), ('z', transform(score, ~ctx.seen & ctx.active[None], 'zscore')),
                              ('rrf', transform(score, ~ctx.seen & ctx.active[None], 'rrf'))]:
            added.append(value[full['users'], full['items']]); names.append('future_linear_' + name + '_' + suffix)
    base_meta = json.loads((project / c['features'] / 'features.json').read_text())
    assert base_meta['feature_names'] + names == meta['feature_names']
    full['features'] = np.concatenate((full['features'], np.stack(added, axis=1)), axis=1)
    np.savez_compressed(out / 'full_features.npz', **full)
    return dict(epochs=epochs, config=teacher, full_feature_sha256=sha256(out / 'full_features.npz'))


def personal_stage(data, project, c, out):
    flat = historical(data, project / c['features'])
    full = serving(data, project, c)
    train_personal(flat, full, data.shape, c, c['personal_epochs']['original'], out / 'original')
    q = prepare(flat, full)
    folds = user_folds(flat['users'], c['user_folds'], c['seed'])
    train_mask, omask = q['mask'].cpu().numpy(), q['outer_mask'].cpu().numpy()
    oof = np.zeros((*train_mask.shape, len(c['experts'])), np.float32)
    outer = np.zeros((*omask.shape, len(c['experts'])), np.float32)
    pop = flat['names'].index('log_pop')
    logpop = q['train'][:, :, pop] * float(q['std'][pop]) + float(q['mean'][pop])
    cross_checks = []
    for j, expert in enumerate(c['experts']):
        for fold in range(c['user_folds']):
            selected, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            assert not set(flat['users'][selected]) & set(flat['users'][held])
            ix, hi = torch.as_tensor(selected, device='cuda'), torch.as_tensor(held, device='cuda')
            mean, std = fold_normalizer(q['train'], q['mask'], ix)
            torch.manual_seed(c['seed']); rng = np.random.default_rng(c['seed'])
            if expert['kind'] == 'tabular':
                model = TabularQueryRanker(q['train'].shape[-1], q['knots'], **{k: c[k] for k in ['hidden', 'members', 'embedding', 'context', 'dropout']}).cuda()
            else:
                cls = CrossQueryRanker if expert['kind'].startswith('cross') else MixtureQueryRanker
                model = cls(q['train'].shape[-1], c['hidden'], expert['kind']).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=c['weight_decay'])
            batch = 16 if expert['kind'] == 'tabular' else 32
            print('EXPERT', j, fold, 'START', flush=True)
            for epoch in range(1, expert['epochs'] + 1):
                model.train(); order = rng.permutation(selected); losses = []
                for start in range(0, len(order), batch):
                    idx = torch.as_tensor(order[start:start+batch], device='cuda')
                    x = (q['train'][idx] - mean) / std
                    if expert['kind'] == 'tabular':
                        loss = member_loss(model.components(x, q['mask'][idx]), q['truth'][idx], q['mask'][idx], q['idcg'][idx], expert['objective'])
                    else:
                        pred = model(x, q['mask'][idx])
                        if expert['rare_power']:
                            loss = frequency_ranking_loss(pred, q['truth'][idx], q['mask'][idx], q['idcg'][idx], expert['objective'], logpop[idx], expert['rare_power'])
                        else:
                            loss = ranking_loss(pred, q['truth'][idx], q['mask'][idx], q['idcg'][idx], expert['objective'])
                    assert torch.isfinite(loss)
                    optimizer.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True); optimizer.step(); losses.append(loss.item())
                if epoch % 5 == 0:
                    print('EXPERT', j, fold, epoch, float(np.mean(losses)), flush=True)
            oof[held, :, j] = infer(model, q['train'][hi], q['mask'][hi], mean, std)
            outer[:, :, j] += infer(model, q['outer'], q['outer_mask'], mean, std) / c['user_folds']
            torch.save(dict(state_dict=model.cpu().state_dict(), config=expert, global_mean=q['mean'], global_std=q['std'],
                            local_mean=mean.cpu(), local_std=std.cpu(), knots=q['knots'], training_users=np.unique(flat['users'][selected])), out / f'expert{j}_fold{fold}.pt')
            cross_checks.append(dict(expert=j, fold=fold, train_users=len(np.unique(flat['users'][selected])), held_users=len(np.unique(flat['users'][held])), overlap=0))
            del model, optimizer; torch.cuda.empty_cache()
    tf, names = prediction_features(oof, train_mask); of, _ = prediction_features(outer, omask)
    flat['features'] = np.concatenate((flat['features'][:, [pop]], tf[train_mask]), axis=1)
    full['features'] = np.concatenate((full['features'][:, [pop]], of[omask]), axis=1)
    np.savez_compressed(out / 'meta_full_features.npz', **full)
    np.savez_compressed(out / 'meta_training.npz', features=flat['features'], labels=flat['labels'], groups=flat['groups'], query_users=flat['users'], query_folds=folds)
    del q, oof, outer, tf, of; gc.collect(); torch.cuda.empty_cache()
    train_personal(flat, full, data.shape, c, c['personal_epochs']['meta'], out / 'meta')
    return dict(historical_queries=len(flat['users']), folds=flat['checks'], crossfit_checks=cross_checks, feature_names=['log_pop'] + names)


def rating_stage(data, project, c, out, linear):
    complete = json.loads((linear / 'complete.json').read_text())
    assert complete['data_hashes'] == data.hashes and complete['fit_interactions'] == len(data.users)
    assert sha256(linear / 'full_features.npz') == complete['details']['full_feature_sha256']
    flat = historical(data, project / c['linear_features'])
    full = arrays(linear / 'full_features.npz'); q = prepare(flat, full)
    rating = np.zeros(q['truth'].shape, np.float32); start = 0
    for j, n in enumerate(flat['groups']):
        rating[j, :n] = flat['ratings'][start:start+n]; start += n
    np.testing.assert_array_equal(rating > 0, q['truth'].cpu().numpy() > 0)
    targets = torch.as_tensor((rating / 5) ** c['rating_power'], device='cuda')
    for seed in c['rating_seeds']:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = TabularQueryRanker(q['train'].shape[-1], q['knots'], **{k:c[k] for k in ['hidden', 'members', 'embedding', 'context', 'dropout']}).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=c['weight_decay'])
        for epoch in range(1, c['rating_epochs'] + 1):
            model.train(); order = rng.permutation(len(q['train'])); losses = []
            for start in range(0, len(order), 16):
                idx = torch.as_tensor(order[start:start+16], device='cuda')
                loss = weighted_member_ce(model.components(q['train'][idx], q['mask'][idx]), targets[idx])
                assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True); optimizer.step(); losses.append(loss.item())
            if epoch % 10 == 0:
                print('RATING', seed, epoch, float(np.mean(losses)), flush=True)
        pred = infer(model, q['outer'], q['outer_mask'])
        np.save(out / f'seed{seed}.npy', score_matrix(pred, full, q['outer_mask'], data.shape))
        torch.save(dict(state_dict=model.cpu().state_dict(), mean=q['mean'], std=q['std'], knots=q['knots'], config=c, seed=seed), out / f'seed{seed}.pt')
        del model, optimizer; torch.cuda.empty_cache()
    return dict(historical_queries=len(flat['users']), folds=flat['checks'], seeds=c['rating_seeds'], epochs=c['rating_epochs'])


def selected_blend(base, original, meta, ratings, eligible):
    # Preserve the exact order used by the validation replay, including rounding.
    stack = .5 * transform(base, eligible, 'zscore') + .5 * (
        .5 * transform(original, eligible, 'zscore') + .5 * transform(meta, eligible, 'zscore'))
    return np.mean([.9 * transform(stack, eligible, 'rrf') + .1 * transform(r, eligible, 'rrf') for r in ratings], axis=0)


def export_stage(data, project, c, out, linear, personal, rating):
    sources = []
    for stage in [linear, personal, rating]:
        m = json.loads((stage / 'complete.json').read_text())
        assert m['status'] == 'complete' and m['data_hashes'] == data.hashes
        assert m['fit_interactions'] == len(data.users) and m['config'] == c
        for f, h in m['artifacts'].items():
            assert sha256(stage / f) == h
        sources.append(dict(source_root=m['source_root'], source_sha256=m['source_sha256']))
    base_manifest = json.loads((project / c['base_scores']).with_name('manifest.json').read_text())
    base = project / c['base_scores']
    assert base_manifest['data_hashes'] == data.hashes and base_manifest['fit_interactions'] == len(data.users)
    assert sha256(base_manifest['submissions']['hybrid_ensemble']['path']) == base_manifest['submissions']['hybrid_ensemble']['sha256']
    ctx = full_context(data)
    # The old v21 CSV must be reproducible from its full-history score matrix.
    oldcsv = out / 'base_v21_check.csv'
    write_submission(oldcsv, data, topk(np.load(base), ctx.seen, ctx.active), ctx.seen)
    assert sha256(oldcsv) == base_manifest['submissions']['hybrid_ensemble']['sha256']
    scores = selected_blend(np.load(base), np.load(personal / 'original.npy'), np.load(personal / 'meta.npy'),
                            [np.load(rating / f'seed{s}.npy') for s in c['rating_seeds']], ~ctx.seen & ctx.active[None])
    np.save(out / 'scores.npy', scores)
    csv = out / 'recommendations.csv'
    checks = write_submission(csv, data, topk(scores, ctx.seen, ctx.active), ctx.seen)
    source = Path(__file__).resolve().parents[1]
    manifest = dict(run_id=out.name, status='complete', smoke=False, utc=datetime.now(timezone.utc).isoformat(),
                    source_commit=subprocess.check_output(['git', '-C', str(project), 'rev-parse', 'HEAD'], text=True).strip(),
                    source_root=str(source), source_sha256=source_hashes(source), stage_sources=sources,
                    data_hashes=data.hashes, fit_interactions=len(data.users), config=c,
                    selected_validation_ndcg20=c['selected_validation_ndcg20'], validation_ndcg20=None,
                    root_scores=str((out / 'scores.npy').resolve()), root_scores_sha256=sha256(out / 'scores.npy'),
                    quota_utc_date=str(datetime.now(timezone.utc).date()),
                    submissions={'hybrid_ensemble':dict(path=str(csv.resolve()), sha256=sha256(csv), parameters=dict(keyword=c['keyword']), checks=checks)})
    dump(out / 'manifest.json', manifest)
    return dict(csv_sha256=sha256(csv), checks=checks)


def source_hashes(source):
    return {str(p.relative_to(source)):sha256(p) for p in source.rglob('*') if p.is_file() and p.suffix in ['.py', '.json', '.sbatch', '.sh', '.txt'] and '__pycache__' not in p.parts}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True); p.add_argument('--config', type=Path, required=True)
    p.add_argument('--stage', choices=['linear', 'personal', 'rating', 'export'], required=True)
    p.add_argument('--out', type=Path, required=True)
    for name in ['linear', 'personal', 'rating']:
        p.add_argument('--' + name, type=Path)
    a = p.parse_args()
    assert os.getenv('SLURM_JOB_ID')
    if a.stage != 'export':
        assert torch.cuda.is_available()
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False; torch.use_deterministic_algorithms(True)
    c = json.loads(a.config.read_text()); data = load_data(a.project.parent / 'data')
    a.out.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=2):
        if a.stage == 'linear': details = linear_stage(data, a.project, c, a.out)
        elif a.stage == 'personal': details = personal_stage(data, a.project, c, a.out)
        elif a.stage == 'rating': details = rating_stage(data, a.project, c, a.out, a.linear)
        else: details = export_stage(data, a.project, c, a.out, a.linear, a.personal, a.rating)
    source = Path(__file__).resolve().parents[1]
    dump(a.out / 'complete.json', dict(status='complete', stage=a.stage, config=c, details=details,
         fit_interactions=len(data.users), data_hashes=data.hashes, validation_ndcg20=None, job_id=os.environ['SLURM_JOB_ID'],
         source_root=str(source), source_sha256=source_hashes(source),
         artifacts={p.name:sha256(p) for p in a.out.iterdir() if p.is_file()}))
    print('COMPLETE', a.out, flush=True)


if __name__ == '__main__':
    main()
