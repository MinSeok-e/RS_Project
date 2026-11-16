"""Reproduce the selected population consensus, refit and export one CSV."""
import argparse,gc,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from .data import load_data,sha256
from .io_utils import dump
from .personal_rating_refit import source_hashes
from .submission_bases import full_context
from .rerank import context
from .ensemble import transform
from .mapped_linear import MappedLinear
from .future_rare_refit import fixed_scores
from .served_population import KINDS,fit,predict
from .evaluation import topk,ranking_metrics,write_submission

KEYS=['train','truth','mask','users','context','outer','outer_mask','outer_context','shape','base','outer_users','outer_items']
def load_inputs(c,full):
    p=Path(c['prepared_parent'])/'full/head_inputs.pt' if full else Path('report/round44/prepared.pt');old=torch.load(p,map_location='cpu',weights_only=False);q={k:old[k] for k in KEYS};del old
    for k in KEYS[:8]:q[k]=q[k].cuda()
    return q,p

def parent_state(c,full,seed):
    p=Path(c['parent_full'])/'full_heads'/f'seed{seed}.pt' if full else Path('report/round63/control')/f'seed{seed}.pt';ck=torch.load(p,map_location='cuda',weights_only=False);state=ck['state_dict'] if full else {k.removeprefix('core.'):v for k,v in ck['state'].items()};return state,p

def combine(heads,q,eligible,fixed,reference,served):
    values=[]
    for head in heads:
        s=.5*(.6*q['base']+.4*transform(head,eligible,'rrf'))+.5*fixed;s[~served]=reference[~served];values.append(s)
    return .5*np.mean(values,0)+.5*reference

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    c=json.loads(a.config.read_text());out=a.out;out.mkdir(parents=True,exist_ok=False);d=load_data('../data');served=np.isin(np.arange(d.shape[0]),d.test_users);assert served.sum()==588;source=Path(__file__).resolve().parents[1];sealed={};parents=[]
    for root in [Path(c['parent_reference_full']),Path(c['parent_full']),Path(c['parent_batch'])]:
        mp=root/'manifest.json' if (root/'manifest.json').exists() else root/'v43/manifest.json';m=json.loads(mp.read_text());assert m['data_hashes']==d.hashes and m['fit_interactions']==len(d.users)==80621;parents.append(m)
        audit=json.loads((root/'independent_replay_audit.json').read_text());assert audit['status']=='passed';oldseal={**json.loads((root/'input_hashes.json').read_text()),**audit.get('artifacts',{})}
        for f,h in oldseal.items():assert sha256(f)==h
        sealed.update(oldseal)
        for f,h in m['source_sha256'].items():assert sha256(Path(m['source_root'])/f)==h
        sealed[str(mp.resolve())]=sha256(mp)
    assert json.loads(Path('report/round74/audit.json').read_text())['status']=='passed'
    inputs=[a.config,Path(c['reference']),Path(c['reference_parent']),Path(c['parent_reference_full'])/'scores.npy',Path('report/round74/audit.json')]
    for kind in KINDS:inputs+=list((Path('report/round74')/kind).glob('seed*.pt'))
    checks={};allpaths=[]
    for full in [False,True]:
        stage=out/('full' if full else 'validation');stage.mkdir();q,qp=load_inputs(c,full);inputs.append(qp);assert len(q['users'])==(3660 if full else 3050);ctx=full_context(d) if full else context(d,d.train_rows,d.valid_rows);eligible=~ctx.seen&ctx.active[None];fixed,used=fixed_scores(c,q,ctx,full);inputs.extend(used);allpaths.extend(used)
        reference=np.load(Path(c['parent_reference_full'])/'scores.npy') if full else np.load(c['reference_parent'])['scores'];heads=[];records=[]
        for kind in KINDS:
            folder=stage/kind;folder.mkdir();bag=[]
            for seed in c['seeds']:
                parent,pp=parent_state(c,full,seed);inputs.append(pp);allpaths.append(pp);m,loss=fit(q,served,kind,seed,parent);s=predict(m,q);state={k:v.detach().cpu() for k,v in m.state_dict().items()};path=folder/f'seed{seed}.pt';torch.save(dict(state=state,kind=kind,seed=seed),path);allpaths.append(path)
                if not full:
                    old=torch.load(f'report/round74/{kind}/seed{seed}.pt',map_location='cpu',weights_only=True)['state']
                    for k,v in state.items():torch.testing.assert_close(v,old[k],atol=0,rtol=0)
                r=MappedLinear(d.shape[0],'quadratic').cuda();r.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['state']);np.testing.assert_array_equal(s,predict(r,q));bag.append(s);records.append(dict(method=kind,seed=seed,loss=loss,weights_reproduced=not full,checkpoint_exact=True));print('FIT',full,kind,seed,loss,flush=True);del m,r,parent;gc.collect();torch.cuda.empty_cache()
            head=np.mean(bag,0);np.save(folder/'head.npy',head);heads.append(head)
            if not full:
                with np.load(f'report/round74/{kind}/predictions.npz') as z:np.testing.assert_array_equal(head,z['head'])
        score=combine(heads,q,eligible,fixed,reference,served);np.save(stage/'scores.npy',score);ranks=topk(score,ctx.seen,ctx.active);np.testing.assert_allclose(score[~served],reference[~served],atol=1e-15,rtol=0);checks['full' if full else 'validation']=records
        if not full:
            with np.load(c['reference']) as z:np.testing.assert_array_equal(score,z['scores']);np.testing.assert_array_equal(ranks,z['rankings'])
            ndcg=ranking_metrics(ranks,d.targets())[0]['ndcg@20'];assert abs(ndcg-c['selected_validation_ndcg20'])<1e-12;dump(out/'extraction_audit.json',dict(status='passed',ndcg20=ndcg,all12weights_and_ranks_exact=True,checks=records))
        else:
            np.save(out/'scores.npy',score);csvcheck=write_submission(out/'recommendations.csv',d,ranks,ctx.seen);dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,served_users=588,validation_ndcg20=None,checks=records))
        del q,heads,fixed,reference,score,bag;gc.collect();torch.cuda.empty_cache()
    sealed.update({str(p.resolve()):sha256(p) for p in set(inputs)});dump(out/'input_hashes.json',sealed)
    rankers=[dict(checkpoint=str(p.resolve()),checkpoint_sha256=sha256(p)) for p in set(allpaths)]
    for m in parents:rankers+=m['rankers']
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=[dict(source_root=m['source_root'],source_sha256=m['source_sha256']) for m in parents],data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=c['selected_validation_ndcg20'],validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,rankers=rankers,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvcheck)})
    dump(out/'manifest.json',manifest)
    for p,h in sealed.items():assert sha256(p)==h
    dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
