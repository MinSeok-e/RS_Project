"""Replay validation, cross-fit all training prefixes, and export calibrated rare insertion."""
import argparse, csv, gc, json, os, pickle, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
from .absolute_tail import Student, to_device, fit, infer
from .vae_insert import subset, probability_features, insert
from .data import load_data, sha256
from .evaluation import topk, ranking_metrics, write_submission
from .personal_rating_refit import source_hashes
from .io_utils import dump


def parent(c, d):
    root = Path(c['parent']); manifest = json.loads((root / 'manifest.json').read_text())
    audit = json.loads((root / 'independent_replay_audit.json').read_text())
    assert manifest['status'] == 'complete' and audit['status'] == 'passed'
    assert manifest['fit_interactions'] == 80621 and manifest['data_hashes'] == d.hashes
    paths = [root / 'manifest.json', root / 'scores.npy']
    for stage in ['validation', 'full']:
        for name in ['prepared.pt', 'predictions.npz', 'preparation_audit.json']:
            path = root / stage / name
            assert sha256(path) == audit['artifacts'][str(path.resolve())]
            paths.append(path)
    assert sha256(root / 'scores.npy') == manifest['root_scores_sha256']
    return manifest, {str(p.resolve()): sha256(p) for p in paths}


def cross_fit(c, d, out):
    assert 'TITAN' in torch.cuda.get_device_name().upper()
    pm, inputs = parent(c, d); selection = json.loads(Path(c['selection_audit']).read_text())
    assert selection['status'] == 'passed' and selection['ndcg20'] == c['reference_ndcg20']
    assert selection['prediction_sha256'] == sha256(c['reference'])
    inputs.update({str(Path(p).resolve()): sha256(p) for p in [c['selection_audit'], c['reference']]})
    checks = []
    for stage in ['validation', 'full']:
        folder = out / stage; folder.mkdir(parents=True, exist_ok=False)
        q = torch.load(Path(c['parent']) / stage / 'prepared.pt', map_location='cpu', weights_only=False)
        q = to_device(q); b = q['train']; folds = len(b['users']) // 610
        assert folds == (5 if stage == 'validation' else 6)
        heads = []
        for fold in range(folds):
            keep = torch.arange(len(b['users']), device='cuda') // 610 != fold
            train = subset(b, keep); held = subset(b, ~keep); qq = dict(q, train=train); bag = []
            for i, seed in enumerate(c['seeds']):
                model, loss = fit(qq, seed, i, c['epochs']); score = infer(model, held, i)
                state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                path = folder / f'fold{fold}_seed{seed}.pt'; torch.save(dict(state=state, held_fold=fold, seed=seed), path)
                if stage == 'validation':
                    original = Path(c['research_root']) / 'oof' / path.name
                    prior = torch.load(original, map_location='cpu', weights_only=True)['state']
                    for k, v in state.items(): torch.testing.assert_close(v, prior[k], atol=0, rtol=0)
                    inputs[str(original.resolve())] = sha256(original)
                replay = Student(610, q['init'][i]); replay.load_state_dict(torch.load(path, map_location='cuda', weights_only=True)['state'])
                np.testing.assert_array_equal(score, infer(replay, held, i))
                checks.append(dict(stage=stage, fold=fold, seed=seed, loss=loss, checkpoint_exact=True, validation_weights_exact=stage == 'validation', sha256=sha256(path)))
                bag.append(score); del model, replay; gc.collect(); torch.cuda.empty_cache()
            heads.append(np.mean(bag, 0)); print('OOF', stage, fold, flush=True)
        head = np.concatenate(heads); np.save(folder / 'head.npy', head)
        if stage == 'validation': np.testing.assert_array_equal(head, np.load(Path(c['research_root']) / 'oof/head.npy'))
        del q, b, qq, train, held, bag; gc.collect(); torch.cuda.empty_cache()
        q = torch.load(Path(c['parent']) / stage / 'prepared.pt', map_location='cpu', weights_only=False)
        x, row, col, w, users = probability_features(q['train'], head); y = q['train']['truth'].numpy()[row, col]
        b = q['outer']; h = np.load(Path(c['parent']) / stage / 'predictions.npz')['head']
        outer_head = h[np.arange(610)[:, None], b['items'].numpy()]
        ox, rr, cc, _, _ = probability_features(b, outer_head)
        packed = dict(x=x, y=y, w=w, users=users, groups=row, outer_x=ox, outer_users=rr, outer_items=b['items'].numpy()[rr, cc], outer_old=b['old'].numpy()[rr, cc])
        if stage == 'validation':
            with np.load(Path(c['research_root']) / 'prepared.npz') as z:
                for key, value in packed.items(): np.testing.assert_array_equal(value, z[key])
        np.savez_compressed(folder / 'calibration.npz', **packed)
        del q, b, x, ox, packed; gc.collect()
    dump(out / 'crossfit_audit.json', dict(status='passed', checks=checks, inputs=inputs, held_query_labels_excluded=True, artifacts={str(p.resolve()): sha256(p) for p in out.rglob('*') if p.is_file()}))


def finish(c, d, out, config):
    try: from catboost import CatBoostClassifier
    except ModuleNotFoundError:
        sys.path.insert(0, '/home/minseok/.local/rs-search-catboost-1.2.10')
        from catboost import CatBoostClassifier
    ca = json.loads((out / 'crossfit_audit.json').read_text()); assert ca['status'] == 'passed'
    for p, h in ca['artifacts'].items(): assert sha256(p) == h
    pm, inputs = parent(c, d); inputs.update(ca['inputs']); allchecks = []; rankers = list(pm['rankers'])
    for stage in ['validation', 'full']:
        folder = out / stage; z = dict(np.load(folder / 'calibration.npz'))
        model = CatBoostClassifier(**c['calibrator']); model.fit(z['x'], z['y'], sample_weight=z['w'])
        value = model.predict(z['outer_x'], prediction_type='RawFormulaVal')
        path = folder / 'calibrator.pkl'; path.write_bytes(pickle.dumps(model))
        replay = pickle.loads(path.read_bytes()); np.testing.assert_array_equal(value, replay.predict(z['outer_x'], prediction_type='RawFormulaVal'))
        if stage == 'validation':
            prior = pickle.loads((Path(c['research_root']) / 'tree6_probability/model.pkl').read_bytes())
            np.testing.assert_array_equal(value, prior.predict(z['outer_x'], prediction_type='RawFormulaVal'))
            np.testing.assert_array_equal(model.get_leaf_values(), prior.get_leaf_values())
            np.testing.assert_array_equal(model.get_tree_leaf_counts(), prior.get_tree_leaf_counts())
        reference = np.load(Path(c['parent']) / 'scores.npy') if stage == 'full' else np.load(Path(c['parent']) / 'validation/predictions.npz')['scores']
        score, added = insert(value, z['outer_users'], z['outer_items'], z['outer_old'], reference)
        fit_rows = np.arange(len(d.users)) if stage == 'full' else d.train_rows
        seen = d.matrix(fit_rows, dtype=bool); eligible = ~seen & seen.any(0)[None]
        assert eligible[added].all(); ranks = topk(score, seen, seen.any(0))
        np.testing.assert_array_equal(ranks, np.argsort(-np.where(eligible, score, -np.inf), axis=1, kind='stable')[:, :20])
        np.savez_compressed(folder / 'predictions.npz', scores=score, rankings=ranks, probability_logits=value)
        if stage == 'validation':
            old = np.load(c['reference']); np.testing.assert_array_equal(score, old['scores']); np.testing.assert_array_equal(ranks, old['rankings'])
            metric, pv = ranking_metrics(ranks, d.targets()); ndcg = metric['ndcg@20']; assert abs(ndcg - c['reference_ndcg20']) < 1e-14
            discount = 1 / np.log2(np.arange(2, 22)); manual = [sum(discount[j] for j, item in enumerate(ranks[u]) if item in set(t)) / discount[:min(20, len(set(t)))].sum() for u, t in enumerate(d.targets())]
            np.testing.assert_allclose(manual, old['ndcg'], atol=1e-14, rtol=0)
            dump(out / 'extraction_audit.json', dict(status='passed', ndcg20=ndcg, all20_oof_weights_exact=True, all_calibration_features_exact=True, trees_logits_scores_ranks_exact=True, independent_fullsort_scalar_dcg=True))
        else:
            np.save(out / 'scores.npy', score); csvcheck = write_submission(out / 'recommendations.csv', d, ranks, seen)
            with (out / 'recommendations.csv').open() as f: rows = list(csv.DictReader(f))
            assert len(rows) == 588
            for row, user, ident in zip(rows, d.test_users, d.test_ids): assert int(row['id']) == ident and list(map(int, row['recommendations'].split())) == d.item_ids[ranks[user]].tolist()
            dump(out / 'full_audit.json', dict(status='passed', fit_interactions=80621, historical_queries=3660, csv=csvcheck, no_old_holdout_evaluation=True, nonadded_scores_exact=True, appended_recommendations=int(added[np.arange(610)[:, None], ranks].sum())))
        rankers.append(dict(checkpoint=str(path.resolve()), checkpoint_sha256=sha256(path))); allchecks.append(dict(stage=stage, saved_calibrator_exact=True)); print('CALIBRATED', stage, flush=True)
    for path in out.rglob('fold*_seed*.pt'): rankers.append(dict(checkpoint=str(path.resolve()), checkpoint_sha256=sha256(path)))
    inputs[str(config.resolve())] = sha256(config); dump(out / 'input_hashes.json', inputs)
    source = Path(__file__).resolve().parents[1]
    sources = [dict(source_root=pm['source_root'], source_sha256=pm['source_sha256']), *pm['stage_sources']]
    manifest = dict(run_id=out.name, status='complete', smoke=False, source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), source_root=str(source), source_sha256=source_hashes(source), stage_sources=sources, rankers=rankers, data_hashes=d.hashes, fit_interactions=80621, historical_queries=3660, selected_validation_ndcg20=ndcg, validation_ndcg20=None, quota_utc_date=str(datetime.now(timezone.utc).date()), config=c, root_scores=str((out / 'scores.npy').resolve()), root_scores_sha256=sha256(out / 'scores.npy'), submissions={'hybrid_ensemble': dict(path=str((out / 'recommendations.csv').resolve()), sha256=sha256(out / 'recommendations.csv'), parameters=dict(keyword=c['keyword']), checks=csvcheck)})
    dump(out / 'manifest.json', manifest)
    dump(out / 'independent_replay_audit.json', dict(status='passed', artifacts={str(p.resolve()): sha256(p) for p in out.rglob('*') if p.is_file()}, exact_validation_retraining=True, independent_quantile_and_fullsort=True, no_fullfit_holdout_evaluation=True))
    dump(out / 'complete.json', dict(status='complete', job=os.environ['SLURM_JOB_ID'])); print('COMPLETE', out, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['oof', 'finish']); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True); args = ap.parse_args()
    assert os.getenv('SLURM_JOB_ID'); torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    c = json.loads(args.config.read_text()); d = load_data('../data'); args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == 'oof': cross_fit(c, d, args.out)
    else: finish(c, d, args.out, args.config)


if __name__ == '__main__': main()
