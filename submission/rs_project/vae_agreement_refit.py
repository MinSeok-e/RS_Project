"""Reproduce the selected tail correction, refit all rows, and audit one CSV."""
import argparse, csv, gc, json, os, subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from .absolute_tail import Student, to_device, fit, infer, dense, compose, frozen
from .vae_agreement_prepare import prepare
from .mixture_quality_refit import seal_parent
from .data import load_data, sha256
from .evaluation import topk, ranking_metrics, write_submission
from .io_utils import dump
from .personal_rating_refit import source_hashes

_file_sha256=sha256
_cache={}
def sha256(path):
    p=Path(path).resolve();st=p.stat();key=(str(p),st.st_size,st.st_mtime_ns,st.st_ctime_ns)
    if key not in _cache:_cache[key]=_file_sha256(p)
    return _cache[key]
from . import mixture_quality_refit as _parents
_parents.sha256=sha256


def independent_student(model, batch):
    ids = [0, 27, 205, 609]
    with torch.no_grad():
        got = model(batch['phi'][ids], batch['users'][ids], batch['context'][ids]).cpu().numpy()
    state = {k: v.detach().double().cpu().numpy() for k, v in model.state_dict().items()}
    x = batch['phi'][ids].double().cpu().numpy(); context = batch['context'][ids].double().cpu().numpy()
    w = state['global_weight'][None] + state['user_weight'][ids] + context @ state['context_weight']
    np.testing.assert_allclose(got, np.einsum('qnd,qd->qn', x, w), atol=1e-4, rtol=1e-5)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(); assert os.getenv('SLURM_JOB_ID')
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    assert 'TITAN' in torch.cuda.get_device_name().upper()
    c = json.loads(args.config.read_text()); out = args.out; out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'manifest.json').exists()
    d = load_data('../data'); prior = Path(c['parent_reference_full'])
    pm = json.loads((prior / 'manifest.json').read_text()); pa = json.loads((prior / 'independent_replay_audit.json').read_text())
    assert pm['status'] == 'complete' and pa['status'] == 'passed' and pm['data_hashes'] == d.hashes and pm['fit_interactions'] == 80621
    sealed = {**json.loads((prior / 'input_hashes.json').read_text()), **pa['artifacts']}
    sources = [dict(source_root=pm['source_root'], source_sha256=pm['source_sha256']), *pm['stage_sources']]
    for source in sources: sealed.update({str(Path(source['source_root']) / k): v for k, v in source['source_sha256'].items()})
    for r in pm['rankers']: sealed[r['checkpoint']] = r['checkpoint_sha256']
    selected = json.loads(Path(c['selection_audit']).read_text()); assert selected['status'] == 'passed' and not selected['smoke'] and selected['ndcg20']==c['selected_validation_ndcg20'] and selected['prediction_sha256']==sha256(c['reference'])
    for path, h in selected.get('artifacts',{}).items(): assert sha256(path) == h
    sealed.update({str(Path(p).resolve()): h for p, h in selected.get('artifacts',{}).items()})
    for path, h in sealed.items(): assert sha256(path) == h, path
    inputs = [args.config, prior / 'manifest.json', prior / 'scores.npy', Path(c['reference']), Path(c['reference_parent']), Path(c['selection_audit']), Path(c['historical_features']) / 'features.json']
    vm, vs, vsrc = seal_parent(c['vae_parent'],d);sealed.update(vs);sources.extend(vsrc)
    rankers = list(pm['rankers'])+vm['rankers']; allchecks = []
    for full in [False, True]:
        folder = out / ('full' if full else 'validation'); folder.mkdir(exist_ok=False)
        q, used = prepare(d, c, full, folder); inputs.extend(used)
        q = to_device(q); b = q['outer']; bag = []; base = []; checks = []
        for i, seed in enumerate(c['seeds']):
            model, loss = fit(q, seed, i, c['epochs']); values = infer(model, b, i)
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            path = folder / f'seed{seed}.pt'; torch.save(dict(state=state, seed=seed), path)
            if not full:
                op = Path(c['reference']).parent / f'seed{seed}.pt'; inputs.append(op)
                original = torch.load(op, map_location='cpu', weights_only=True)['state']
                for k, v in state.items(): torch.testing.assert_close(v, original[k], atol=0, rtol=0)
            replay = Student(610, q['init'][i]); replay.load_state_dict(torch.load(path, map_location='cuda', weights_only=True)['state'])
            np.testing.assert_array_equal(values, infer(replay, b, i)); independent_student(replay, b)
            hold = frozen(b).cpu().numpy(); np.testing.assert_array_equal(values[hold], b['teachers'][i].cpu().numpy()[hold])
            bag.append(values); base.append(b['teachers'][i].cpu().numpy()); rankers.append(dict(checkpoint=str(path.resolve()), checkpoint_sha256=sha256(path)))
            checks.append(dict(seed=seed, loss=loss, saved_model_exact=True, independent_numpy_linear=True, old_nonrare_scores_frozen=True, validation_weights_exact=not full))
            print('FIT', full, checks[-1], flush=True); del model, replay; gc.collect(); torch.cuda.empty_cache()
        head = dense(np.mean(bag, 0), b, b['pool'], d.shape); basehead = dense(np.mean(base, 0), b, b['old'], d.shape)
        seen = d.matrix(np.arange(len(d.users)) if full else d.train_rows, dtype=bool); eligible = ~seen & seen.any(0)[None]
        reference = np.load(prior / 'scores.npy') if full else np.load(c['reference_parent'])['scores']
        score = compose(head, basehead, reference, eligible)
        np.testing.assert_array_equal(compose(basehead, basehead, reference, eligible), reference)
        ranks = topk(score, seen, seen.any(0))
        np.testing.assert_array_equal(ranks, np.argsort(-np.where(eligible, score, -np.inf), axis=1, kind='stable')[:, :20])
        np.savez_compressed(folder / 'predictions.npz', head=head, basehead=basehead, scores=score, rankings=ranks)
        if not full:
            with np.load(c['reference']) as z:
                for k, v in [('head', head), ('basehead', basehead), ('scores', score), ('rankings', ranks)]: np.testing.assert_array_equal(v, z[k])
                pv = z['ndcg'].copy()
            metric = ranking_metrics(ranks, d.targets())[0]['ndcg@20']
            assert abs(metric - c['selected_validation_ndcg20']) < 1e-14
            discount = 1 / np.log2(np.arange(2, 22))
            manual = [sum(discount[j] for j, item in enumerate(ranks[u]) if item in set(t)) / discount[:min(20, len(set(t)))].sum() for u, t in enumerate(d.targets())]
            np.testing.assert_allclose(manual, pv, atol=1e-14, rtol=0)
            dump(out / 'extraction_audit.json', dict(status='passed', ndcg20=metric, features_initialization_all4weights_and_scores_exact=True, independent_fullsort_scalar_dcg=True, checks=checks))
        else:
            np.save(out / 'scores.npy', score); csvcheck = write_submission(out / 'recommendations.csv', d, ranks, seen)
            with (out / 'recommendations.csv').open() as f: rows = list(csv.DictReader(f))
            assert len(rows) == 588
            for row, user, ident in zip(rows, d.test_users, d.test_ids): assert int(row['id']) == ident and list(map(int, row['recommendations'].split())) == d.item_ids[ranks[user]].tolist()
            dump(out / 'full_audit.json', dict(status='passed', fit_interactions=80621, historical_queries=3660, checks=checks, csv=csvcheck, validation_ndcg20=None, independent_id_order_verified=True))
        allchecks.extend(checks); del q, b, bag, base, score, head, basehead; gc.collect(); torch.cuda.empty_cache()
    sealed.update({str(p.resolve()): sha256(p) for p in set(inputs)}); dump(out / 'input_hashes.json', sealed)
    rankers=list({r['checkpoint']:r for r in rankers}.values());sources=list({r['source_root']:r for r in sources}.values())
    source = Path(__file__).resolve().parents[1]
    manifest = dict(run_id=out.name, status='complete', smoke=False, source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), source_root=str(source), source_sha256=source_hashes(source), stage_sources=sources, rankers=rankers, data_hashes=d.hashes, fit_interactions=80621, historical_queries=3660, selected_validation_ndcg20=metric, validation_ndcg20=None, quota_utc_date=str(datetime.now(timezone.utc).date()), config=c, root_scores=str((out / 'scores.npy').resolve()), root_scores_sha256=sha256(out / 'scores.npy'), submissions={'hybrid_ensemble': dict(path=str((out / 'recommendations.csv').resolve()), sha256=sha256(out / 'recommendations.csv'), parameters=dict(keyword=c['keyword']), checks=csvcheck)})
    dump(out / 'manifest.json', manifest)
    artifacts = {str(p.resolve()): sha256(p) for p in out.rglob('*') if p.is_file()}
    dump(out / 'independent_replay_audit.json', dict(status='passed', artifacts=artifacts, exact_validation_retraining=True, full_checkpoints_exact=True, independent_numpy_student_and_fullsort=True, all_parent_hashes_verified=True, no_fullfit_holdout_evaluation=True))
    dump(out / 'complete.json', dict(status='complete', job=os.environ['SLURM_JOB_ID'], peak_gpu_bytes=torch.cuda.max_memory_allocated()))
    print('COMPLETE', out, flush=True)


if __name__ == '__main__': main()
