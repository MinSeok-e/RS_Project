"""Reproduce the selected validation head, then refit and export the fixed ensemble."""
import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from .data import load_data, sha256
from .rerank import context
from .submission_bases import full_context
from .context_models import descriptors
from .context_refit import stats_for
from .personal_rating_refit import arrays, historical, source_hashes
from .user_balanced import fit_user_balanced
from .ensemble import transform
from .evaluation import topk, ranking_metrics, write_submission
from .io_utils import dump


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert os.getenv('SLURM_JOB_ID')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=False)
    out, config = args.out, json.loads(args.config.read_text())
    selected = config['selected_export']
    data = load_data('../data')
    source = Path(__file__).resolve().parents[1]
    cache, parent = Path(config['features']), Path(config['parent_full'])
    meta = json.loads((cache/'features.json').read_text())
    assert meta['data_hashes'] == data.hashes
    parent_manifest = json.loads((parent/'manifest.json').read_text())
    assert parent_manifest['data_hashes'] == data.hashes
    assert parent_manifest['fit_interactions'] == len(data.users)
    assert json.loads((parent/'full_audit.json').read_text())['status'] == 'passed'
    seal = json.loads(Path(config['parent_input_seal']).read_text())
    reused = [parent/'full_features.npz', parent/'training_features.npz',
              Path(config['v24_scores']), Path(config['residual_scores'])]
    for path in reused:
        assert sha256(path) == seal[str(path.resolve())]
    inputs = [args.config, cache/'features.json', parent/'manifest.json', parent/'full_audit.json',
              Path(config['parent_input_seal']), Path(config['validation_predictions']),
              Path(config['validation_shared'])] + reused + list(cache.glob('*.npz'))
    inputs += list(Path(config['validation_heads']).glob('*.pt'))
    stats = stats_for(data, meta)
    valctx = context(data, data.train_rows, data.valid_rows)
    flat, outer = historical(data, cache, include_last=False), arrays(cache/'outer.npz')
    head, extraction = fit_user_balanced(data, flat, outer, stats[:len(flat['users'])],
                                        descriptors(valctx), config['fit'], out/'validation_heads',
                                        Path(config['validation_heads']))
    eligible = ~valctx.seen & valctx.active[None]
    val = .6*transform(arrays(config['validation_shared'])['scores'], eligible, 'rrf') + .4*transform(head, eligible, 'rrf')
    reference = arrays(config['validation_predictions'])
    np.testing.assert_allclose(head, reference['scores'], atol=5e-6, rtol=1e-5)
    np.testing.assert_array_equal(topk(val, valctx.seen, valctx.active), reference['rankings'])
    metric = ranking_metrics(topk(val, valctx.seen, valctx.active), data.targets())[0]['ndcg@20']
    assert abs(metric-selected['validation_ndcg20']) < 1e-12
    dump(out/'extraction_audit.json', dict(status='passed', ndcg20=metric,
         exact_validation_ranks=True, checkpoints=extraction, full_refit_holdout_score=None))

    fullctx = full_context(data)
    full, old = arrays(parent/'full_features.npz'), arrays(parent/'training_features.npz')
    flat = historical(data, cache)
    for key in ['groups', 'labels', 'users', 'counts']:
        np.testing.assert_array_equal(old[key], flat[key])
    flat['features'] = old['features']
    assert flat['features'].shape[1] == 48 and len(flat['users']) == 3660
    assert not fullctx.seen[full['users'], full['items']].any()
    head, checks = fit_user_balanced(data, flat, full, stats, descriptors(fullctx),
                                     config['fit'], out/'full_heads')
    np.save(out/'head.npy', head)
    eligible = ~fullctx.seen & fullctx.active[None]
    shared = .9*transform(np.load(config['v24_scores']), eligible, 'rrf') + .1*transform(np.load(config['residual_scores']), eligible, 'rrf')
    score = .6*transform(shared, eligible, 'rrf') + .4*transform(head, eligible, 'rrf')
    np.save(out/'scores.npy', score)
    csv_checks = write_submission(out/'recommendations.csv', data, topk(score, fullctx.seen, fullctx.active), fullctx.seen)
    write_submission(out/'replay.csv', data, topk(np.load(out/'scores.npy'), fullctx.seen, fullctx.active), fullctx.seen)
    assert sha256(out/'recommendations.csv') == sha256(out/'replay.csv')
    dump(out/'input_hashes.json', {str(p.resolve()): sha256(p) for p in inputs})
    manifest = dict(run_id=out.name, status='complete', smoke=False,
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        source_root=str(source), source_sha256=source_hashes(source), data_hashes=data.hashes,
        fit_interactions=len(data.users), historical_queries=len(flat['users']),
        selected_validation_ndcg20=metric, validation_ndcg20=None,
        quota_utc_date=str(datetime.now(timezone.utc).date()), selected_export=selected, config=config,
        root_scores=str((out/'scores.npy').resolve()), root_scores_sha256=sha256(out/'scores.npy'),
        rankers=[dict(checkpoint=str(p.resolve()), checkpoint_sha256=sha256(p)) for p in (out/'full_heads').glob('*.pt')],
        submissions={'hybrid_ensemble': dict(path=str((out/'recommendations.csv').resolve()),
            sha256=sha256(out/'recommendations.csv'), parameters=dict(keyword=selected['keyword']), checks=csv_checks)})
    dump(out/'manifest.json', manifest)
    dump(out/'full_audit.json', dict(status='passed', fit_interactions=len(data.users),
         historical_queries=len(flat['users']), checkpoints=checks, csv_replay_exact=True,
         checks=csv_checks, validation_ndcg20=None))
    dump(out/'complete.json', dict(status='complete', job=os.environ['SLURM_JOB_ID']))
    print('COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
