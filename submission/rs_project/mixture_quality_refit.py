"""Refit the selected within-range quality gate on audited full-data parents."""
import argparse, csv, gc, json, os, subprocess
from pathlib import Path
from datetime import datetime, timezone
import joblib
import numpy as np
import torch
from .context_quality_gate import rrf, quality, combine
from .disagreement_quality import fit_gate, weight
from .data import load_data, sha256
from .evaluation import topk, ranking_metrics, write_submission
from .personal_rating_refit import source_hashes
from .io_utils import dump


def seal_parent(path, data):
    path = Path(path)
    m = json.loads((path / 'manifest.json').read_text())
    audit = json.loads((path / 'independent_replay_audit.json').read_text())
    assert m['status'] == 'complete' and audit['status'] == 'passed'
    assert m['fit_interactions'] == len(data.users) == 80621 and m['data_hashes'] == data.hashes
    sealed = {**json.loads((path / 'input_hashes.json').read_text()), **audit['artifacts']}
    sources = [dict(source_root=m['source_root'], source_sha256=m['source_sha256']), *m.get('stage_sources', [])]
    for src in sources:
        sealed.update({str(Path(src['source_root']) / k): v for k, v in src['source_sha256'].items()})
    for r in m['rankers']: sealed[r['checkpoint']] = r['checkpoint_sha256']
    sealed[str((path / 'manifest.json').resolve())] = sha256(path / 'manifest.json')
    for p, h in sealed.items(): assert sha256(p) == h, p
    return m, sealed, sources


def treecheck(m, x):
    x = x[:100]; expected = np.full(len(x), float(m._baseline_prediction[0, 0]))
    for stage in m._predictors:
        nodes = stage[0].nodes
        for j, row in enumerate(x):
            i = 0
            while not nodes[i]['is_leaf']:
                n = nodes[i]; assert not n['is_categorical']; value = row[int(n['feature_idx'])]
                left = bool(n['missing_go_to_left']) if np.isnan(value) else value <= n['num_threshold']
                i = int(n['left'] if left else n['right'])
            expected[j] += nodes[i]['value']
    np.testing.assert_allclose(expected, m.predict(x), atol=1e-14, rtol=1e-12)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); assert os.getenv('SLURM_JOB_ID'); torch.set_num_threads(2)
    c = json.loads(a.config.read_text()); out = a.out; out.mkdir(parents=True, exist_ok=False); d = load_data('../data')
    pm, sealed, sources = seal_parent(c['tail_parent'], d)
    gateparent = Path(c['gate_parent']); qp = Path(c['quality_parent']); rankers = list(pm['rankers'])
    inputs = [a.config]; metric = None
    for full in [False, True]:
        stage = 'full' if full else 'validation'; folder = out / stage; folder.mkdir()
        path = Path(c['prepared_parent']) / 'full/head_inputs.pt' if full else Path('report/round44/prepared.pt')
        q = torch.load(path, map_location='cpu', weights_only=False); inputs.append(path)
        mask = q['mask'].numpy(); truth = q['truth'].numpy(); users = q['users'].numpy()
        if full:
            ideal = np.cumsum(1 / np.log2(np.arange(2, 22))).astype(np.float32)
            ids = np.argmin(np.abs(q['idcg'].numpy()[:, None] - ideal[None]), 1)
            np.testing.assert_array_equal(q['idcg'].numpy(), ideal[ids]); counts = ids + 1
        else: counts = q['true_counts'].numpy()
        means = []
        for obj in ['ce', 'focus']:
            rr = np.zeros((*mask.shape, 3)); assigned = np.zeros(len(mask), int)
            for f in range(6 if full else 5):
                parent = qp / stage / 'oof' / f'{f}_{obj}'; meta = json.loads((parent / 'results.json').read_text()); path = parent / 'held_predictions.npz'
                assert meta['status'] == 'passed' and meta['held_fit_weights_zero'] and sha256(path) == meta['prediction_sha256']
                with np.load(path) as z:
                    ix = z['indices']; np.testing.assert_array_equal(q['fold_index'][ix], f); assigned[ix] += 1
                    for j, kind in enumerate(['oof_binary', 'oof_rating4', 'categorical_crps']): rr[ix, :, j] = rrf(z[kind], mask[ix])
                inputs.extend([path, parent / 'results.json'])
            assert (assigned == 1).all(); means.append(rr.mean(2))
        first, second = means
        endpoint = quality(second, truth, mask, counts) - quality(first, truth, mask, counts)
        y = quality(.25 * first + .75 * second, truth, mask, counts) - quality(.75 * first + .25 * second, truth, mask, counts)
        path = gateparent / stage / 'features_targets.npz'; inputs.append(path)
        assert str(path.resolve()) in sealed
        with np.load(path) as z:
            x = z['context']; ox = z['outer_context']; np.testing.assert_array_equal(users, z['users']); np.testing.assert_array_equal(endpoint, z['target'])
        if not full:
            path = Path(c['validation_targets']); inputs.append(path)
            with np.load(path) as z:
                for k, v in [('context', x), ('outer_context', ox), ('target', y), ('users', users)]: np.testing.assert_array_equal(v, z[k])
        state, cv = fit_gate(x, y, users, d.shape[0]); w = weight(state, ox); treecheck(state['model'], ox)
        path = folder / 'gate.joblib'; joblib.dump(state, path); np.testing.assert_array_equal(w, weight(joblib.load(path), ox))
        repeat, cv2 = fit_gate(x, y, users, d.shape[0]); assert cv == cv2; np.testing.assert_array_equal(w, weight(repeat, ox))
        rankers.append(dict(checkpoint=str(path.resolve()), checkpoint_sha256=sha256(path)))
        np.savez_compressed(folder / 'features_targets.npz', context=x, outer_context=ox, target=y, users=users); np.save(folder / 'weights.npy', w)
        if not full:
            selection = json.loads(Path(c['validation_selection']).read_text()); assert cv == selection['selections']['mixture_tree']['cv']
            with np.load(c['validation_weights']) as z: np.testing.assert_array_equal(w, z['mixture_tree'])
        vals = []
        for p in (c['head_parents'] if full else c['validation_parents']):
            path = Path(p) / 'scores.npy' if full else Path(p); inputs.append(path)
            vals.append(np.load(path) if full else np.load(path)['scores'])
        oldpath = gateparent / 'scores.npy' if full else Path(c['validation_gate'])
        tailpath = Path(c['tail_parent']) / 'scores.npy' if full else Path(c['validation_tail'])
        inputs.extend([oldpath, tailpath]); old = np.load(oldpath) if full else np.load(oldpath)['scores']; tail = np.load(tailpath) if full else np.load(tailpath)['scores']
        delta = tail - old; np.testing.assert_array_equal(old + delta, tail)
        score = combine(*vals, w) + delta; seen = d.matrix(np.arange(len(d.users)) if full else d.train_rows, dtype=bool)
        ranks = topk(score, seen, seen.any(0)); np.testing.assert_array_equal(ranks, np.argsort(-np.where(~seen & seen.any(0)[None], score, -np.inf), axis=1, kind='stable')[:, :20])
        np.save(folder / 'scores.npy', score)
        dump(folder / 'gate_audit.json', dict(status='passed', cv=cv, fit_queries=len(y), checkpoint_exact=True, repeated_fit_exact=True, independent_tree_paths=True, outer_labels_used=False))
        if not full:
            with np.load(c['validation_reference']) as z: np.testing.assert_array_equal(score, z['scores']); np.testing.assert_array_equal(ranks, z['rankings'])
            metric = ranking_metrics(ranks, d.targets())[0]['ndcg@20']; assert abs(metric - c['selected_validation_ndcg20']) < 1e-14
            dump(out / 'extraction_audit.json', dict(status='passed', ndcg20=metric, targets_features_cv_weights_scores_ranks_exact=True))
        else:
            np.save(out / 'scores.npy', score); check = write_submission(out / 'recommendations.csv', d, ranks, seen)
            with (out / 'recommendations.csv').open() as f: rows = list(csv.DictReader(f))
            assert len(rows) == 588
            for row, u, ident in zip(rows, d.test_users, d.test_ids): assert int(row['id']) == ident and list(map(int, row['recommendations'].split())) == d.item_ids[ranks[u]].tolist()
            dump(out / 'full_audit.json', dict(status='passed', fit_interactions=80621, historical_queries=3660, csv=check, full_gate_refit=True, independent_id_mapping=True, validation_ndcg20=None))
        print('PASSED', stage, flush=True); del q, rr, means, first, second, truth, score, vals; gc.collect()
    inputs.extend(Path(c[k]) for k in ['validation_reference', 'validation_targets', 'validation_selection', 'validation_weights'])
    sealed.update({str(p.resolve()): sha256(p) for p in inputs}); dump(out / 'input_hashes.json', sealed)
    source = Path(__file__).resolve().parents[1]
    m = dict(run_id=out.name, status='complete', smoke=False, source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), source_root=str(source), source_sha256=source_hashes(source), stage_sources=sources, rankers=rankers, data_hashes=d.hashes, fit_interactions=80621, historical_queries=3660, selected_validation_ndcg20=metric, validation_ndcg20=None, quota_utc_date=str(datetime.now(timezone.utc).date()), config=c, root_scores=str((out / 'scores.npy').resolve()), root_scores_sha256=sha256(out / 'scores.npy'), submissions={'hybrid_ensemble': dict(path=str((out / 'recommendations.csv').resolve()), sha256=sha256(out / 'recommendations.csv'), parameters=dict(keyword=c['keyword']), checks=check)})
    dump(out / 'manifest.json', m); artifacts = {str(p.resolve()): sha256(p) for p in out.rglob('*') if p.is_file()}
    dump(out / 'independent_replay_audit.json', dict(status='passed', artifacts=artifacts, all_parent_hashes_verified=True, gate_refit_and_checkpoint_exact=True, independent_fullsort=True, no_fullfit_holdout_evaluation=True))
    print('COMPLETE', out, flush=True)


if __name__ == '__main__': main()
