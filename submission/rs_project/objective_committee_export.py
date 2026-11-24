"""Equal-score committee of two audited full-data recommendation models."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import load_data
from .evaluation import topk, ranking_metrics, write_submission
from .io_utils import dump
from .personal_rating_refit import source_hashes


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def combine(first, second):
    assert first.shape == second.shape and first.ndim == 2
    assert np.isfinite(first).all() and np.isfinite(second).all()
    return .5 * first + .5 * second


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    assert os.getenv('SLURM_JOB_ID')
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    c = json.loads(a.config.read_text())
    d = load_data('../data')
    inputs = {str(a.config.resolve()): digest(a.config)}
    values = []
    for path in c['validation_parents']:
        with np.load(path) as z:
            values.append(z['scores'].copy())
        inputs[str(Path(path).resolve())] = digest(path)
    score = combine(*values)
    seen = d.matrix(d.train_rows, dtype=bool)
    active = seen.any(0)
    rank = topk(score, seen, active)
    with np.load(c['validation_reference']) as z:
        np.testing.assert_array_equal(score, z['scores'])
        np.testing.assert_array_equal(rank, z['rankings'])
        pv = z['ndcg'].copy()
    inputs[str(Path(c['validation_reference']).resolve())] = digest(c['validation_reference'])
    metric = ranking_metrics(rank, d.targets())[0]['ndcg@20']
    assert abs(metric - c['selected_validation_ndcg20']) < 1e-12
    discount = 1 / np.log2(np.arange(2, 22))
    manual = [sum(discount[j] for j, i in enumerate(rank[u]) if i in set(t)) /
              discount[:min(len(set(t)), 20)].sum() for u, t in enumerate(d.targets())]
    np.testing.assert_allclose(pv, manual, atol=1e-14, rtol=0)
    np.savez_compressed(out/'validation.npz', scores=score, rankings=rank, ndcg=pv)
    dump(out/'extraction_audit.json', dict(status='passed', ndcg20=metric,
        exact_selected_scores=True, exact_selected_ranks=True, independent_dcg=True))
    seen = d.matrix(np.arange(len(d.users)), dtype=bool)
    active = seen.any(0)
    values, stages, rankers, parents = [], [], {}, []
    checked = {}
    for path in c['parent_manifests']:
        path = Path(path)
        m = json.loads(path.read_text())
        assert m['status'] == 'complete' and not m['smoke']
        assert m['data_hashes'] == d.hashes and m['fit_interactions'] == len(d.users) == 80621
        folder = path.parent
        audit = json.loads((folder/'independent_replay_audit.json').read_text())
        assert audit['status'] == 'passed'
        assert json.loads((folder/'extraction_audit.json').read_text())['status'] == 'passed'
        sealed = {**json.loads((folder/'input_hashes.json').read_text()), **audit['artifacts']}
        parent_stages = [dict(source_root=m['source_root'], source_sha256=m['source_sha256']),
                         *m.get('stage_sources', [])]
        for stage in parent_stages:
            sealed.update({str(Path(stage['source_root'])/name): h
                           for name, h in stage['source_sha256'].items()})
        for ranker in m.get('rankers', []):
            sealed[ranker['checkpoint']] = ranker['checkpoint_sha256']
            rankers[ranker['checkpoint']] = ranker
        for name, h in sealed.items():
            if name not in checked:
                checked[name] = digest(name)
            assert checked[name] == h, name
        score_path = Path(m['root_scores'])
        assert digest(score_path) == m['root_scores_sha256']
        value = np.load(score_path)
        parent_csv = out / (m['run_id'] + '.csv')
        write_submission(parent_csv, d, topk(value, seen, active), seen)
        assert digest(parent_csv) == m['submissions']['hybrid_ensemble']['sha256']
        inputs.update({str(path.resolve()): digest(path), str(score_path.resolve()): digest(score_path),
                       str((folder/'independent_replay_audit.json').resolve()): digest(folder/'independent_replay_audit.json')})
        values.append(value)
        stages.extend(parent_stages)
        parents.append(dict(run_id=m['run_id'], fit_interactions=m['fit_interactions'],
                            historical_queries=m.get('historical_queries'), parent_csv_exact=True,
                            cached_fullfit_checkpoint_audit_verified=True))
    score = combine(*values)
    np.save(out/'scores.npy', score)
    rank = topk(score, seen, active)
    checks = write_submission(out/'recommendations.csv', d, rank, seen)
    expected = np.argsort(-np.where(~seen & active[None], np.load(out/'scores.npy'), -np.inf),
                          axis=1, kind='stable')[:, :20]
    np.testing.assert_array_equal(rank, expected)
    with (out/'recommendations.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(d.test_users) == 588
    for row, user, ident in zip(rows, d.test_users, d.test_ids):
        assert int(row['id']) == ident
        movies = list(map(int, row['recommendations'].split()))
        assert movies == d.item_ids[expected[user]].tolist() and len(set(movies)) == 20
    source = Path(__file__).resolve().parents[1]
    manifest = dict(run_id=out.name, status='complete', smoke=False,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
        source_root=str(source), source_sha256=source_hashes(source), stage_sources=stages,
        rankers=list(rankers.values()), data_hashes=d.hashes, fit_interactions=80621,
        historical_queries=3660, selected_validation_ndcg20=metric, validation_ndcg20=None,
        quota_utc_date=str(datetime.now(timezone.utc).date()), config=c,
        root_scores=str((out/'scores.npy').resolve()), root_scores_sha256=digest(out/'scores.npy'),
        submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),
            sha256=digest(out/'recommendations.csv'), parameters=dict(keyword=c['keyword']), checks=checks)})
    dump(out/'manifest.json', manifest)
    inputs.update(checked)
    dump(out/'input_hashes.json', inputs)
    dump(out/'full_audit.json', dict(status='passed', parents=parents, checks=checks,
        operation='Fixed equal average of already refitted and audited parents; no new fitted parameters',
        validation_ndcg20=None))
    artifacts = {str((out/name).resolve()):digest(out/name) for name in
                 ['scores.npy','validation.npz','recommendations.csv','manifest.json']}
    dump(out/'independent_replay_audit.json', dict(status='passed', artifacts=artifacts,
        parent_checkpoint_audits_verified=True, parent_csvs_exact=True,
        independent_fullsort_and_id_mapping=True, no_fullfit_holdout_evaluation=True))
    dump(out/'complete.json', dict(status='complete', job=os.environ['SLURM_JOB_ID']))
    print('COMPLETE', out, checks, flush=True)


if __name__ == '__main__':
    main()
