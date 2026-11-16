"""Reproduce the selected validation model and refit its fixed full-data blend."""
import argparse, json, os, subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from .data import load_data, sha256
from .io_utils import dump
from .personal_rating_refit import source_hashes
from .ensemble import transform
from .evaluation import topk, ranking_metrics, write_submission
from .lrec_square import fit, predict

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    c=json.loads(a.config.read_text());out=a.out;out.mkdir(parents=True,exist_ok=False);d=load_data('../data');source=Path(__file__).resolve().parents[1]
    prior=Path(c['parent_reference_full']);pm=json.loads((prior/'manifest.json').read_text());pa=json.loads((prior/'independent_replay_audit.json').read_text())
    assert pm['data_hashes']==d.hashes and pm['fit_interactions']==80621 and pa['status']=='passed'
    assert sha256(prior/'scores.npy')==c['parent_scores_sha256']
    sealed={**json.loads((prior/'input_hashes.json').read_text()),**pa['artifacts']}
    for f,h in sealed.items():assert sha256(f)==h
    for f,h in pm['source_sha256'].items():assert sha256(Path(pm['source_root'])/f)==h
    assert json.loads(Path('report/round136/audit.json').read_text())['status']=='passed'
    inputs=[a.config,prior/'manifest.json',prior/'scores.npy',Path('report/round136/audit.json')]+[Path(c[k]) for k in ['reference','reference_component','reference_checkpoint','reference_parent']]
    checkpoints=[]
    for full in [False,True]:
        stage=out/('full' if full else 'validation');stage.mkdir();rows=np.arange(len(d.users)) if full else d.train_rows
        xx=d.matrix(rows,dtype=np.float32);active=np.flatnonzero(xx.any(0));x=torch.tensor(xx[:,active],device='cuda');weight=fit(x,c['regularization'])
        s=np.full(d.shape,-1e6,np.float32);s[:,active]=predict(x,weight).cpu().numpy()
        checkpoint=stage/'model.pt';torch.save(dict(weight=weight.cpu(),active=active.tolist(),fit_interactions=len(rows),regularization=c['regularization'],data_hashes=d.hashes),checkpoint);checkpoints.append(checkpoint)
        base=np.load(prior/'scores.npy') if full else np.load(c['reference_parent'])['scores'];eligible=(xx==0)&xx.any(0)[None]
        score=(1-c['component_weight'])*base+c['component_weight']*transform(s,eligible,'rrf');ranks=topk(score,xx,xx.any(0))
        np.save(stage/'component.npy',s);np.save(stage/'scores.npy',score)
        if not full:
            old=torch.load(c['reference_checkpoint'],map_location='cpu',weights_only=False)
            assert old['selected']['reg']==c['regularization'];torch.testing.assert_close(weight.cpu(),old['weight'],atol=0,rtol=0)
            np.testing.assert_array_equal(s,np.load(c['reference_component'])['scores'])
            with np.load(c['reference']) as z:np.testing.assert_array_equal(score,z['scores']);np.testing.assert_array_equal(ranks,z['rankings'])
            metric=ranking_metrics(ranks,d.targets())[0]['ndcg@20'];assert abs(metric-c['selected_validation_ndcg20'])<1e-12
            dump(out/'extraction_audit.json',dict(status='passed',ndcg20=metric,weights_scores_and_rankings_exact=True))
        else:
            np.save(out/'scores.npy',score);csvcheck=write_submission(out/'recommendations.csv',d,ranks,xx.astype(bool))
            # Reconfirm the reused, audited parent artifact describes these full-data rankings.
            write_submission(stage/'parent_replay.csv',d,topk(base,xx,xx.any(0)),xx.astype(bool))
            assert sha256(stage/'parent_replay.csv')==pm['submissions']['hybrid_ensemble']['sha256']
            dump(out/'full_audit.json',dict(status='passed',fit_interactions=len(rows),served_users=len(d.test_ids),active_items=len(active),parent_replay_exact=True))
        print('FIT',full,len(rows),flush=True)
    sealed.update({str(f.resolve()):sha256(f) for f in inputs});dump(out/'input_hashes.json',sealed)
    rankers=pm['rankers']+[dict(checkpoint=str(f.resolve()),checkpoint_sha256=sha256(f)) for f in checkpoints]
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256']),*pm.get('stage_sources',[])],data_hashes=d.hashes,fit_interactions=80621,selected_validation_ndcg20=c['selected_validation_ndcg20'],validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,rankers=rankers,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvcheck)})
    dump(out/'manifest.json',manifest);print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
