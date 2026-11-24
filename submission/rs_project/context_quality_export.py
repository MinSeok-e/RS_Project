"""Audit the extracted gate, audited full-fit parents, and exact final CSV."""
import argparse
import csv
import json
import os
import subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from .data import load_data
from .evaluation import topk,ranking_metrics,write_submission
from .io_utils import dump
from .personal_rating_refit import source_hashes
from .objective_committee_export import digest
from .context_quality_gate import fit_gate,weight,combine


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2)
    c=json.loads(a.config.read_text());out=a.out;assert out.exists() and not (out/'manifest.json').exists()
    d=load_data('../data');inputs={str(a.config.resolve()):digest(a.config)};artifacts={};weights={};rankers={}
    for stage in ['validation','full']:
        folder=out/stage/'gate/0';meta=json.loads((folder/'results.json').read_text());assert meta['status']=='passed' and not meta['outer_labels_used']
        assert digest(folder/'gate.npz')==meta['gate_sha256'] and digest(folder/'weights.npy')==meta['weights_sha256']
        with np.load(folder/'targets.npz') as z:
            state,cv=fit_gate(z['context'],z['delta'],z['users'],d.shape[0])
        assert cv==meta['cv']
        with np.load(folder/'gate.npz') as z:
            for k,v in state.items():np.testing.assert_array_equal(v,z[k])
        qp=Path(meta['prepared']);assert digest(qp)==meta['prepared_sha256']
        q=torch.load(qp,map_location='cpu',weights_only=False)
        weights[stage]=weight(state,q['outer_context'].numpy().astype(float));del q
        np.testing.assert_array_equal(weights[stage],np.load(folder/'weights.npy'))
        inputs[str(qp.resolve())]=digest(qp)
        for p in (out/stage).rglob('results.json'):
            m=json.loads(p.read_text());assert m['status']=='passed'
            artifacts[str(p.resolve())]=digest(p)
            for check in m.get('checks',[]):
                if 'path' in check:
                    assert digest(check['path'])==check['sha256']
                    artifacts[check['path']]=check['sha256']
                    assert digest(check['parent'])==check['parent_sha256']
                    inputs[check['parent']]=check['parent_sha256']
                elif 'model_sha256' in check:
                    cp=p.parent/f"seed{check['seed']}.pt";sp=p.parent/f"scores_seed{check['seed']}.npy"
                    assert digest(cp)==check['model_sha256'] and digest(sp)==check['score_sha256']
                    artifacts[str(cp.resolve())]=digest(cp);artifacts[str(sp.resolve())]=digest(sp)
            for proof in m.get('teacher_proofs',[]):
                for r in proof:
                    assert digest(r['source'])==r['sha256'];inputs[r['source']]=r['sha256']
            if 'prediction_sha256' in m:
                pp=p.parent/'held_predictions.npz';assert digest(pp)==m['prediction_sha256'];artifacts[str(pp.resolve())]=digest(pp)
        for p in folder.iterdir():artifacts[str(p.resolve())]=digest(p)
    values=[]
    for p in c['validation_parents']:
        with np.load(p) as z:values.append(z['scores'].copy())
        inputs[str(Path(p).resolve())]=digest(p)
    score=combine(*values,weights['validation']);seen=d.matrix(d.train_rows,dtype=bool);active=seen.any(0);ranks=topk(score,seen,active)
    with np.load(c['validation_reference']) as z:
        np.testing.assert_array_equal(score,z['scores']);np.testing.assert_array_equal(ranks,z['rankings']);pv=z['ndcg'].copy()
    metric=ranking_metrics(ranks,d.targets())[0]['ndcg@20'];assert abs(metric-c['selected_validation_ndcg20'])<1e-12
    discount=1/np.log2(np.arange(2,22));manual=[sum(discount[j] for j,i in enumerate(ranks[u]) if i in set(t))/discount[:min(len(set(t)),20)].sum() for u,t in enumerate(d.targets())]
    np.testing.assert_allclose(pv,manual,atol=1e-14,rtol=0)
    np.savez_compressed(out/'validation.npz',scores=score,rankings=ranks,ndcg=pv)
    inputs[str(Path(c['validation_reference']).resolve())]=digest(c['validation_reference'])
    dump(out/'extraction_audit.json',dict(status='passed',ndcg20=metric,all120_oof_heads_exact=True,quality_targets_gate_weights_scores_ranks_exact=True,independent_dcg=True))
    seen=d.matrix(np.arange(len(d.users)),dtype=bool);active=seen.any(0);values=[];stages=[];parents=[];checked={}
    for path in c['parent_manifests']:
        path=Path(path);m=json.loads(path.read_text());folder=path.parent
        assert m['status']=='complete' and not m['smoke'] and m['data_hashes']==d.hashes and m['fit_interactions']==80621
        audit=json.loads((folder/'independent_replay_audit.json').read_text());assert audit['status']=='passed'
        assert json.loads((folder/'extraction_audit.json').read_text())['status']=='passed'
        sealed={**json.loads((folder/'input_hashes.json').read_text()),**audit['artifacts']}
        parent_stages=[dict(source_root=m['source_root'],source_sha256=m['source_sha256']),*m.get('stage_sources',[])]
        for s in parent_stages:sealed.update({str(Path(s['source_root'])/name):h for name,h in s['source_sha256'].items()})
        for r in m.get('rankers',[]):sealed[r['checkpoint']]=r['checkpoint_sha256'];rankers[r['checkpoint']]=r
        for name,h in sealed.items():
            if name not in checked:checked[name]=digest(name)
            assert checked[name]==h,name
        sp=Path(m['root_scores']);assert digest(sp)==m['root_scores_sha256'];value=np.load(sp)
        cp=out/(m['run_id']+'.csv');write_submission(cp,d,topk(value,seen,active),seen)
        assert digest(cp)==m['submissions']['hybrid_ensemble']['sha256']
        inputs.update({str(path.resolve()):digest(path),str(sp.resolve()):digest(sp),str((folder/'independent_replay_audit.json').resolve()):digest(folder/'independent_replay_audit.json')})
        values.append(value);stages.extend(parent_stages);parents.append(dict(run_id=m['run_id'],fit_interactions=80621,parent_csv_exact=True))
    score=combine(*values,weights['full']);np.save(out/'scores.npy',score);ranks=topk(score,seen,active)
    checks=write_submission(out/'recommendations.csv',d,ranks,seen)
    expected=np.argsort(-np.where(~seen&active[None],np.load(out/'scores.npy'),-np.inf),axis=1,kind='stable')[:,:20]
    np.testing.assert_array_equal(ranks,expected)
    with (out/'recommendations.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==len(d.test_users)==588
    for row,user,ident in zip(rows,d.test_users,d.test_ids):
        assert int(row['id'])==ident;items=list(map(int,row['recommendations'].split()))
        assert items==d.item_ids[expected[user]].tolist() and len(set(items))==20
    inputs.update(checked);dump(out/'input_hashes.json',inputs)
    for path,h in artifacts.items():
        if path.endswith('.pt') or path.endswith('/gate.npz'):rankers[path]=dict(checkpoint=path,checkpoint_sha256=h)
    source=Path(__file__).resolve().parents[1]
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=stages,rankers=list(rankers.values()),data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=metric,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=digest(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=digest(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=checks)})
    dump(out/'manifest.json',manifest)
    dump(out/'full_audit.json',dict(status='passed',parents=parents,checks=checks,fit_interactions=80621,historical_queries=3660,full_gate_refit=True,validation_ndcg20=None))
    artifacts.update({str((out/name).resolve()):digest(out/name) for name in ['manifest.json','recommendations.csv','scores.npy','validation.npz']})
    dump(out/'independent_replay_audit.json',dict(status='passed',artifacts=artifacts,parent_checkpoints_verified=True,parent_csvs_exact=True,grouped_cv_refit_replay=True,independent_fullsort_and_id_mapping=True,no_fullfit_holdout_evaluation=True))
    dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,checks,flush=True)


if __name__=='__main__':main()
