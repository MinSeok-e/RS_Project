"""Refit one selected expanded-pool EMA ranker without a parent-score blend."""
import argparse,copy,gc,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .data import load_data,sha256
from .neural_ranker import QueryRanker,pack
from .linear_future import independent_positive_loss
from .query_tabular import fit_preprocessing
from .evaluation import topk,ranking_metrics,write_submission
from .personal_rating_refit import source_hashes
from .vae_leaf_shrink import audited_parent
from .io_utils import dump

class SelectedModel(nn.Module):
    def __init__(self):
        super().__init__();self.net=QueryRanker(108,128,'deepset')
    def forward(self,x,mask):return self.net(x,mask)

def predict(model,x,mask):
    model.eval()
    with torch.no_grad():return torch.cat([model(x[i:i+16],mask[i:i+16]) for i in range(0,len(x),16)]).cpu().numpy()

def fit(x,y,mask,c,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);model=SelectedModel().cuda()
    averaged=copy.deepcopy(model).eval()
    for p in averaged.parameters():p.requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    for epoch in range(c['epochs']):
        model.train();order=rng.permutation(np.arange(len(x)))
        for begin in range(0,len(order),16):
            ix=torch.tensor(order[begin:begin+16],device='cuda')
            scores=model(x[ix],mask[ix]);loss=independent_positive_loss(scores,y[ix].bool()&mask[ix],mask[ix]);assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);optimizer.step()
            with torch.no_grad():
                for p,a in zip(model.parameters(),averaged.parameters()):a.mul_(c['ema']).add_(p,alpha=1-c['ema'])
    return averaged

def run_stage(c,d,stage,output):
    full=stage=='full';folder=output/stage;folder.mkdir(parents=True,exist_ok=False)
    froot=Path(c['feature_directory'])/stage;path=froot/'features.npz';audit=json.loads((froot/'feature_audit.json').read_text());assert audit['status']=='passed' and sha256(path)==audit['sha256']
    z=dict(np.load(path));groups=np.bincount(z['groups']);outergroups=np.bincount(z['outer_users'],minlength=610)
    assert len(groups)==(3660 if full else 3050)
    mu,sd,knots=fit_preprocessing(z['x'],bins=4)
    x,y,mask=pack(z['x'],z['y'],groups,int(groups.max()),mu,sd)
    ox,_,om=pack(z['outer_x'],None,outergroups,int(outergroups.max()),mu,sd)
    x=x.clamp(-10,10);ox=ox.clamp(-10,10);bag=[];checks=[]
    for seed in c['seeds']:
        model=fit(x,y,mask,c,seed);value=predict(model,ox,om);state={k:v.detach().cpu() for k,v in model.state_dict().items()}
        checkpoint=folder/f'seed{seed}.pt';torch.save(dict(state_dict=state,mean=mu,std=sd,knots=knots,seed=seed,epochs=c['epochs'],ema=c['ema']),checkpoint)
        replay=SelectedModel().cuda();replay.load_state_dict(torch.load(checkpoint,weights_only=False)['state_dict'])
        np.testing.assert_array_equal(value,predict(replay,ox,om))
        if not full:
            old=torch.load(Path(c['selected_models'])/f'seed{seed}.pt',weights_only=False,map_location='cpu')
            assert old['epochs']==c['epochs'] and old['config']['ema']==c['ema']
            np.testing.assert_array_equal(mu,old['mean']);np.testing.assert_array_equal(sd,old['std']);assert state.keys()==old['state_dict'].keys()
            for k,v in state.items():torch.testing.assert_close(v,old['state_dict'][k],atol=0,rtol=0)
        checks.append(dict(seed=seed,checkpoint_exact=True,selected_weights_exact=not full,checkpoint_sha256=sha256(checkpoint)))
        bag.append(value[om.cpu().numpy()]);del model,replay;gc.collect();torch.cuda.empty_cache();print('FIT',stage,seed,flush=True)
    score=np.full(d.shape,-1e6,np.float64);score[z['outer_users'],z['outer_items']]=np.mean(bag,0)
    rows=np.arange(len(d.users)) if full else d.train_rows;seen=d.matrix(rows,dtype=bool);ranks=topk(score,seen,seen.any(0))
    eligible=~seen&seen.any(0)[None];np.testing.assert_array_equal(ranks,np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20])
    pool=np.zeros(d.shape,bool);pool[z['outer_users'],z['outer_items']]=True;assert pool[np.arange(610)[:,None],ranks].all()
    if not full:
        ref=np.load(c['reference']);np.testing.assert_array_equal(score,ref['scores']);np.testing.assert_array_equal(ranks,ref['rankings'])
        metric,per=ranking_metrics(ranks,d.targets());assert abs(metric['ndcg@20']-c['reference_ndcg20'])<1e-14
        np.testing.assert_allclose([r['ndcg'] for r in per],ref['ndcg'],atol=1e-14,rtol=0)
        np.savez_compressed(folder/'predictions.npz',scores=score,rankings=ranks,ndcg=ref['ndcg'])
        dump(output/'extraction_audit.json',dict(status='passed',ndcg20=metric['ndcg@20'],exact_features_weights_scores_ranks=True,validation_checkpoints=3,no_v88_score_blend=True))
    else:
        np.savez_compressed(folder/'predictions.npz',scores=score,rankings=ranks);np.save(output/'scores.npy',score)
        csvcheck=write_submission(output/'recommendations.csv',d,ranks,seen)
        dump(output/'full_audit.json',dict(status='passed',fit_interactions=len(d.users),historical_queries=3660,full_refit_checkpoints=3,csv=csvcheck,no_old_holdout_evaluation=True,no_v88_score_blend=True))
    dump(output/(stage+'_complete.json'),dict(status='passed',source_sha256=sha256(__file__),feature_sha256=sha256(path),checks=checks,job=os.environ['SLURM_JOB_ID']))
    print('STAGE_PASSED',stage,flush=True)

def export(c,configpath,d,output):
    parent,pm,pa=audited_parent(c['feature_parent'],d);inputs={str(configpath.resolve()):sha256(configpath)};rankers=list(pm['rankers'])
    for path in [Path(c['reference']),Path(c['selected_models'])/'results.json',*[Path(c['selected_models'])/f'seed{s}.pt' for s in c['seeds']]]:inputs[str(path.resolve())]=sha256(path)
    for stage in ['validation','full']:
        proof=json.loads((output/(stage+'_complete.json')).read_text());assert proof['status']=='passed' and proof['source_sha256']==sha256(__file__)
        folder=Path(c['feature_directory'])/stage;a=json.loads((folder/'feature_audit.json').read_text())
        assert a['status']=='passed' and proof['feature_sha256']==sha256(folder/'features.npz')==a['sha256']
        inputs.update(a['input_hashes']);inputs[str((folder/'features.npz').resolve())]=a['sha256']
        for ck in (output/stage).glob('seed*.pt'):rankers.append(dict(checkpoint=str(ck.resolve()),checkpoint_sha256=sha256(ck)))
    for path,h in inputs.items():assert sha256(path)==h,path
    full=json.loads((output/'full_audit.json').read_text());assert full['status']=='passed' and full['fit_interactions']==80621
    assert json.loads((output/'extraction_audit.json').read_text())['status']=='passed'
    source=Path(__file__).resolve().parents[1]
    manifest=dict(run_id=output.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256']),*pm['stage_sources']],rankers=list({r['checkpoint']:r for r in rankers}.values()),data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=c['reference_ndcg20'],validation_ndcg20=None,no_v88_score_blend=True,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,root_scores=str((output/'scores.npy').resolve()),root_scores_sha256=sha256(output/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((output/'recommendations.csv').resolve()),sha256=sha256(output/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=full['csv'])})
    dump(output/'manifest.json',manifest);dump(output/'input_hashes.json',inputs)
    dump(output/'independent_replay_audit.json',dict(status='passed',exact_validation_refit=True,no_v88_score_blend=True,no_old_holdout_evaluation=True,artifacts={str(p.resolve()):sha256(p) for p in output.rglob('*') if p.is_file()}))
    dump(output/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('EXPORT_COMPLETE',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=['validation','full']);p.add_argument('--export',action='store_true');a=p.parse_args()
    assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    c=json.loads(a.config.read_text());d=load_data('../data');a.out.mkdir(parents=True,exist_ok=True)
    if a.export:export(c,a.config,d,a.out)
    else:assert a.stage;run_stage(c,d,a.stage,a.out)
if __name__=='__main__':main()
