"""Reproduce the selected context kernel head and refit its frozen recipe."""
import argparse,gc,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from .data import load_data,sha256
from .personal_rating_refit import source_hashes,arrays
from .segmented_refit import archived_components
from .context_kernel import ContextKernel,fit,predict
from .submission_bases import full_context
from .rerank import context
from .ensemble import transform
from .evaluation import topk,ranking_metrics,write_submission
from .io_utils import dump


def load_inputs(c,full):
    q=torch.load(Path(c['prepared_parent'])/('full' if full else 'validation')/'head_inputs.pt',map_location='cpu',weights_only=False)
    if not full:
        ref=torch.load('report/round44/prepared.pt',map_location='cpu',weights_only=False)
        for k in ['train','truth','mask','users','context','outer','outer_mask','outer_context']:torch.testing.assert_close(q[k],ref[k],atol=0,rtol=0)
    for k in ['train','truth','mask','users','context','outer','outer_mask','outer_context']:q[k]=q[k].cuda()
    return q


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert os.getenv('SLURM_JOB_ID')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    c=json.loads(a.config.read_text());out=a.out;out.mkdir(parents=True,exist_ok=False);data=load_data('../data');parent=Path(c['prepared_parent']);source=Path(__file__).resolve().parents[1]
    m=json.loads((parent/'v49/manifest.json').read_text());assert m['data_hashes']==data.hashes and m['fit_interactions']==len(data.users)==80621
    audit=json.loads((parent/'independent_replay_audit.json').read_text());assert audit['status']=='passed'
    sealed={**json.loads((parent/'input_hashes.json').read_text()),**audit['artifacts']}
    sealed.update({r['checkpoint']:r['checkpoint_sha256'] for r in m['rankers']})
    inputs=[a.config,parent/'validation/head_inputs.pt',parent/'full/head_inputs.pt',Path('report/round44/prepared.pt'),Path(c['reference'])]+list(Path(c['reference']).parent.glob('seed*.pt'))
    sealed.update({str(p.resolve()):sha256(p) for p in inputs})
    for p,h in sealed.items():assert sha256(p)==h,p
    for p,h in m['source_sha256'].items():assert sha256(Path(m['source_root'])/p)==h
    dump(out/'input_hashes.json',sealed);checks={}
    for full in [False,True]:
        stage=out/('full' if full else 'validation');stage.mkdir();q=load_inputs(c,full);ctx=full_context(data) if full else context(data,data.train_rows,data.valid_rows);bag=[];reports=[]
        for seed in c['seeds']:
            model,head,loss=fit(q,seed,c['epochs']);state={k:v.detach().cpu() for k,v in model.state_dict().items()};path=stage/f'seed{seed}.pt';torch.save(dict(state=state,seed=seed,config=c),path)
            if not full:
                original=torch.load(Path(c['reference']).parent/f'seed{seed}.pt',map_location='cpu',weights_only=False)['state'];original={k:v for k,v in original.items() if k!='knots'};assert state.keys()==original.keys()
                for k,v in state.items():torch.testing.assert_close(v,original[k],atol=0,rtol=0)
            ck=torch.load(path,map_location='cuda',weights_only=False)['state'];replay=ContextKernel(data.shape[0],ck['centers'],ck['width']).cuda();replay.load_state_dict(ck);np.testing.assert_array_equal(predict(replay,q),head)
            bag.append(head);reports.append(dict(seed=seed,loss=loss,checkpoint_exact=True,original_weights_exact=not full));print('FIT',full,seed,loss,flush=True);del model,replay;gc.collect();torch.cuda.empty_cache()
        head=np.mean(bag,0);np.save(stage/'head.npy',head);fixed,_=archived_components(data,c,q,full);eligible=~ctx.seen&ctx.active[None];score=.5*(.6*q['base']+.4*transform(head,eligible,'rrf'))+.5*fixed;ranks=topk(score,ctx.seen,ctx.active)
        if not full:
            ref=arrays(c['reference']);np.testing.assert_array_equal(head,ref['head']);np.testing.assert_array_equal(score,ref['scores']);np.testing.assert_array_equal(ranks,ref['rankings']);ndcg=ranking_metrics(ranks,data.targets())[0]['ndcg@20'];assert abs(ndcg-c['selected_validation_ndcg20'])<1e-12
            dump(out/'extraction_audit.json',dict(status='passed',ndcg20=ndcg,weights_scores_ranks_exact=True,checkpoints=reports))
        else:
            np.save(out/'scores.npy',score);csvchecks=write_submission(out/'recommendations.csv',data,ranks,ctx.seen);checks=reports
        del q,bag,head,score,fixed;gc.collect();torch.cuda.empty_cache()
    dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,validation_ndcg20=None,checkpoints=checks))
    rankers=m['rankers']+[dict(checkpoint=str(p.resolve()),checkpoint_sha256=sha256(p)) for p in (out/'full').glob('seed*.pt')]
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=[dict(source_root=m['source_root'],source_sha256=m['source_sha256'])]+m['stage_sources'],data_hashes=data.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=c['selected_validation_ndcg20'],validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,rankers=rankers,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvchecks)})
    dump(out/'manifest.json',manifest)
    for p,h in sealed.items():assert sha256(p)==h,p
    dump(out/'complete.json',dict(status='complete',manifest=str((out/'manifest.json').resolve()),job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
