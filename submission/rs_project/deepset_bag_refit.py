"""Refit the fixed three-seed DeepSets ensemble and blend with v86."""
import argparse,gc,json,os,subprocess
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
from .data import load_data,sha256
from .neural_ranker import QueryRanker,ranking_loss,pack
from .query_tabular import fit_preprocessing
from .ensemble import transform
from .evaluation import topk,ranking_metrics,write_submission
from .personal_rating_refit import source_hashes
from .vae_leaf_shrink import audited_parent
from .pair_evidence import prepare_features
from .io_utils import dump

def predict(model,x,mask):
    model.eval()
    with torch.no_grad():return torch.cat([model(x[i:i+16],mask[i:i+16]) for i in range(0,len(x),16)]).cpu().numpy()

def fit_model(x,y,mask,seed,epochs):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);model=QueryRanker(108,128,'deepset').cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    for ep in range(epochs):
        model.train();order=rng.permutation(np.arange(len(x)))
        for begin in range(0,len(order),16):
            ix=torch.tensor(order[begin:begin+16],device='cuda');score=model(x[ix],mask[ix]);loss=ranking_loss(score,y[ix],mask[ix],None,'list_ce');assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step()
    return model

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True);c=json.loads(a.config.read_text());d=load_data('../data');out=a.out;out.mkdir(parents=True,exist_ok=False);selection=json.loads(Path(c['selection_result']).read_text());assert selection['status']=='passed' and selection['new_best'] and selection['selected']['ndcg20']==c['reference_ndcg20'];assert selection['epochs']==c['epochs'] and selection['seeds']==c['seeds'];parent,pm,pa=audited_parent(c['score_parent'],d);cache,cm,ca=audited_parent(c['calibration_parent'],d);inputs={str(a.config.resolve()):sha256(a.config)};rankers=list(pm['rankers']);checks=[]
    for stage in ['validation','full']:
        full=stage=='full';folder=out/stage;folder.mkdir();feature_folder=Path(c['feature_directory'])/stage;featurepath=feature_folder/'features.npz';cachepath=cache/stage/'calibration.npz';assert sha256(cachepath)==ca['artifacts'][str(cachepath.resolve())];inputs[str(cachepath.resolve())]=sha256(cachepath)
        if not featurepath.exists():
            feature_folder.mkdir(parents=True,exist_ok=False);legacy_path=Path(c['legacy_full']) if full else Path('report/round44/prepared.pt');legacy=torch.load(legacy_path,weights_only=False,map_location='cpu');prepare_features(dict(np.load(cachepath)),d,full,feature_folder,legacy);del legacy
        proof=json.loads((feature_folder/'feature_audit.json').read_text());assert proof['status']=='passed' and sha256(featurepath)==proof['sha256'];assert not full or proof['historical_queries']==3660;inputs[str(featurepath.resolve())]=sha256(featurepath);z=dict(np.load(featurepath));groups=np.bincount(z['groups']);og=np.bincount(z['outer_users'],minlength=610);mean,std,knots=fit_preprocessing(z['x'],bins=4);x,y,mask=pack(z['x'],z['y'],groups,int(groups.max()),mean,std);ox,_,om=pack(z['outer_x'],None,og,int(og.max()),mean,std);x=x.clamp(-10,10);ox=ox.clamp(-10,10);preds=[]
        for seed in c['seeds']:
            model=fit_model(x,y,mask,seed,c['epochs']);value=predict(model,ox,om);state={k:v.detach().cpu() for k,v in model.state_dict().items()};path=folder/f'seed{seed}.pt';torch.save(dict(state_dict=state,mean=mean,std=std,knots=knots,seed=seed,epochs=c['epochs'],hidden=128),path);replay=QueryRanker(108,128,'deepset').cuda();replay.load_state_dict(torch.load(path,weights_only=False)['state_dict']);np.testing.assert_array_equal(value,predict(replay,ox,om))
            if not full:
                prior=torch.load(Path(c['selected_models'])/f'seed{seed}.pt',weights_only=False,map_location='cpu');np.testing.assert_array_equal(mean,prior['mean']);np.testing.assert_array_equal(std,prior['std'])
                for k,v in state.items():torch.testing.assert_close(v,prior['state_dict'][k],atol=0,rtol=0)
            rankers.append(dict(checkpoint=str(path.resolve()),checkpoint_sha256=sha256(path)));preds.append(value[om.cpu().numpy()]);del model,replay;gc.collect();torch.cuda.empty_cache();print('FIT',stage,seed,flush=True)
        head=np.full(d.shape,-1e6,np.float64);head[z['outer_users'],z['outer_items']]=np.mean(preds,0);rows=np.arange(len(d.users)) if full else d.train_rows;seen=d.matrix(rows,dtype=bool);eligible=~seen&seen.any(0)[None];refpath=parent/'scores.npy' if full else parent/'validation/predictions.npz';assert sha256(refpath)==pa['artifacts'][str(refpath.resolve())];reference=np.load(refpath) if full else np.load(refpath)['scores'];score=(1-c['alpha'])*reference+c['alpha']*transform(head,eligible,'rrf');rank=topk(score,seen,seen.any(0));np.testing.assert_array_equal(rank,np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20]);np.savez_compressed(folder/'predictions.npz',scores=score,rankings=rank,head=head)
        if not full:
            expected=np.load(c['reference']);np.testing.assert_array_equal(score,expected['scores']);np.testing.assert_array_equal(rank,expected['rankings']);np.testing.assert_array_equal(head,np.load(Path(c['selected_models'])/'standalone.npz')['scores']);metric,per=ranking_metrics(rank,d.targets());assert metric['ndcg@20']==c['reference_ndcg20'];np.testing.assert_allclose([v['ndcg'] for v in per],expected['ndcg'],atol=1e-14,rtol=0);dump(out/'extraction_audit.json',dict(status='passed',ndcg20=metric['ndcg@20'],exact_features_weights_scores_ranks=True,three_seeds=True))
        else:
            np.save(out/'scores.npy',score);csvcheck=write_submission(out/'recommendations.csv',d,rank,seen);dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,three_seed_full_refit=True,csv=csvcheck,no_old_holdout_evaluation=True))
        for path in feature_folder.rglob('*.pt'):rankers.append(dict(checkpoint=str(path.resolve()),checkpoint_sha256=sha256(path)))
        checks.append(dict(stage=stage,checkpoint_exact=True,features_verified=True));print('REPLAY',stage,flush=True);del z,x,y,mask,ox,om,head,score;gc.collect();torch.cuda.empty_cache()
    inputs[str(Path(c['legacy_full']).resolve())]=sha256(c['legacy_full']);dump(out/'input_hashes.json',inputs);source=Path(__file__).resolve().parents[1];stages=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256']),*pm['stage_sources']];rankers=list({v['checkpoint']:v for v in rankers}.values());manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=stages,rankers=rankers,data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=c['reference_ndcg20'],validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvcheck)});dump(out/'manifest.json',manifest);dump(out/'independent_replay_audit.json',dict(status='passed',checks=checks,artifacts={str(path.resolve()):sha256(path) for path in out.rglob('*') if path.is_file()},exact_validation_refit=True,no_old_holdout_evaluation=True));dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
