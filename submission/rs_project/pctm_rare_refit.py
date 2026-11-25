"""Exactly replay rare-PCTM validation heads, refit all rows, export committee."""
import argparse, csv, gc, json, os, subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from .data import load_data, sha256
from .io_utils import dump
from .personal_rating_refit import source_hashes
from .submission_bases import full_context
from .rerank import context
from .ensemble import transform
from .future_rare_refit import fixed_scores
from .served_population_refit import parent_state
from .served_population import predict
from .positive_focus_refit import load_inputs, teacher_for, linear_component
from .pctm_rare import KINDS, MODES, Residual, fit, confidence
from .pctm_rare_features import prepare
from .mixture_quality_refit import seal_parent
from .evaluation import topk, ranking_metrics, write_submission


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(); assert os.getenv('SLURM_JOB_ID'); torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    assert 'TITAN' in torch.cuda.get_device_name().upper(); c = json.loads(a.config.read_text()); out = a.out; out.mkdir(parents=True, exist_ok=False); d = load_data('../data')
    pm, sealed, sources = seal_parent(c['audited_parent'], d)
    inputs = [a.config, Path(c['reference']), Path(c['reference_parent']), Path(c['parent_reference_full']) / 'scores.npy']; rankers = list(pm['rankers']); checks = []
    selected = json.loads(Path(c['selection_audit']).read_text()); assert selected['status'] == 'passed' and selected['ndcg20'] == c['selected_validation_ndcg20']
    inputs.append(Path(c['selection_audit']))
    for path, h in selected['sources'].items(): assert sha256(path) == h; inputs.append(Path(path))
    for full in [False, True]:
        stage = out / ('full' if full else 'validation'); stage.mkdir(); q, qp = load_inputs(c, full); inputs.append(qp)
        ctx = full_context(d) if full else context(d, d.train_rows, d.valid_rows); eligible = ~ctx.seen & ctx.active[None]
        fixed, used = fixed_scores(c, q, ctx, full); inputs.extend(used)
        reference = np.load(Path(c['parent_reference_full']) / 'scores.npy') if full else np.load(c['reference_parent'])['scores']
        teachers = {}
        for seed in c['seeds']:
            teacher, paths, proof = teacher_for(c, q, full, seed); teachers[seed] = (teacher, proof); inputs.extend(paths)
        precision = confidence(torch.stack([teachers[seed][0] for seed in c['seeds']]), q['mask'])
        inputs.extend(prepare(d, c, full, q, stage)); linear, used = linear_component(c, d, full); inputs.extend(used); committee = []
        for objective in ['ce', 'focus']:
            objdir = stage / objective; objdir.mkdir(); finals = []
            for kind in KINDS:
                folder = objdir / kind; folder.mkdir(); bag = []
                for seed in c['seeds']:
                    teacher, proof = teachers[seed]; parent, pp = parent_state(c, full, seed); inputs.append(pp)
                    m, loss = fit(q, teacher, parent, kind, seed, precision, c['epochs'], objective=objective)
                    head = predict(m, q); state = {k: v.detach().cpu() for k, v in m.state_dict().items()}; path = folder / f'seed{seed}.pt'
                    torch.save(dict(state=state, mode=MODES[kind], seed=seed, objective=objective, teacher_proof=proof, lookahead_trace=m.lookahead_trace), path)
                    if not full:
                        original = Path(c['ranker_reference']) / ('pctm_rare_' + objective) / kind
                        op = original / f'seed{seed}.pt'; old = torch.load(op, map_location='cpu', weights_only=True)['state']; inputs.append(op)
                        for k, v in state.items(): torch.testing.assert_close(v, old[k], atol=0, rtol=0)
                        tp = original / f'seed{seed}_trajectory.pt'; inputs.append(tp); trace = torch.load(tp, map_location='cpu', weights_only=True)
                        for key in ['trajectory', 'before_sync', 'gradients']: torch.testing.assert_close(m.lookahead_trace[key], trace[key], atol=0, rtol=0)
                        del old, trace
                    replay = Residual(d.shape[0], MODES[kind], parent).cuda(); replay.load_state_dict(torch.load(path, map_location='cuda', weights_only=True)['state']); np.testing.assert_array_equal(head, predict(replay, q)); bag.append(head)
                    rankers.append(dict(checkpoint=str(path.resolve()), checkpoint_sha256=sha256(path)))
                    checks.append(dict(full=full, objective=objective, branch=kind, seed=seed, loss=loss, parent_frozen=True, checkpoint_exact=True, validation_weights_and_60step_trajectory_exact=not full))
                    print('FIT', full, objective, kind, seed, loss, flush=True); del m, replay, parent, state; gc.collect(); torch.cuda.empty_cache()
                head = np.mean(bag, 0); np.save(folder / 'head.npy', head)
                score = .5 * (.6 * q['base'] + .4 * transform(head, eligible, 'rrf')) + .5 * fixed; finals.append(score)
                if not full:
                    with np.load(Path(c['ranker_reference']) / ('pctm_rare_' + objective) / kind / 'predictions.npz') as z:
                        np.testing.assert_array_equal(head, z['head']); np.testing.assert_array_equal(score, z['scores'])
            score = .95 * (.5 * reference + .5 * np.mean(finals, 0)) + .05 * transform(linear, eligible, 'rrf')
            np.save(objdir / 'scores.npy', score); committee.append(score)
            if not full:
                with np.load(Path(c['ranker_reference']) / ('pctm_rare_' + objective) / 'predictions.npz') as z: np.testing.assert_array_equal(score, z['scores'])
        score = .5 * committee[0] + .5 * committee[1]; np.save(stage / 'scores.npy', score); ranks = topk(score, ctx.seen, ctx.active)
        np.testing.assert_array_equal(ranks, np.argsort(-np.where(eligible, score, -np.inf), axis=1, kind='stable')[:, :20])
        if not full:
            with np.load(c['reference']) as z: np.testing.assert_array_equal(score, z['scores']); np.testing.assert_array_equal(ranks, z['rankings']); pv = z['ndcg'].copy()
            metric = ranking_metrics(ranks, d.targets())[0]['ndcg@20']; assert abs(metric - c['selected_validation_ndcg20']) < 1e-14
            disc = 1 / np.log2(np.arange(2, 22)); manual = [sum(disc[j] for j, i in enumerate(ranks[u]) if i in set(t)) / disc[:min(20, len(set(t)))].sum() for u, t in enumerate(d.targets())]; np.testing.assert_allclose(manual, pv, atol=1e-14, rtol=0)
            dump(out / 'extraction_audit.json', dict(status='passed', ndcg20=metric, all24_weights_trajectories_heads_scores_ranks_exact=True, independent_dcg=True))
        else:
            np.save(out / 'scores.npy', score); csvcheck = write_submission(out / 'recommendations.csv', d, ranks, ctx.seen)
            with (out / 'recommendations.csv').open() as f: rows = list(csv.DictReader(f))
            assert len(rows) == 588
            for row, u, ident in zip(rows, d.test_users, d.test_ids): assert int(row['id']) == ident and list(map(int, row['recommendations'].split())) == d.item_ids[ranks[u]].tolist()
            dump(out / 'full_audit.json', dict(status='passed', fit_interactions=80621, historical_queries=3660, csv=csvcheck, checks=checks, validation_ndcg20=None))
        del q, teachers, teacher, precision, committee, finals, fixed, reference, score, bag, linear; gc.collect(); torch.cuda.empty_cache()
    sealed.update({str(p.resolve()): sha256(p) for p in set(inputs)}); dump(out / 'input_hashes.json', sealed); source = Path(__file__).resolve().parents[1]
    manifest = dict(run_id=out.name, status='complete', smoke=False, source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), source_root=str(source), source_sha256=source_hashes(source), stage_sources=sources, rankers=rankers, data_hashes=d.hashes, fit_interactions=80621, historical_queries=3660, selected_validation_ndcg20=metric, validation_ndcg20=None, quota_utc_date=str(datetime.now(timezone.utc).date()), config=c, root_scores=str((out / 'scores.npy').resolve()), root_scores_sha256=sha256(out / 'scores.npy'), submissions={'hybrid_ensemble': dict(path=str((out / 'recommendations.csv').resolve()), sha256=sha256(out / 'recommendations.csv'), parameters=dict(keyword=c['keyword']), checks=csvcheck)})
    dump(out / 'manifest.json', manifest); artifacts = {str(p.resolve()): sha256(p) for p in out.rglob('*') if p.is_file()}
    dump(out / 'independent_replay_audit.json', dict(status='passed', artifacts=artifacts, exact_validation_retraining=True, full_checkpoints_exact=True, independent_fullsort_id_mapping=True, all_parent_hashes_verified=True, no_fullfit_holdout_evaluation=True))
    print('COMPLETE', out, flush=True)


if __name__ == '__main__': main()
