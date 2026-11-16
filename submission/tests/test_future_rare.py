"""Independently reconstruct future inputs, candidate rows and full serving CSV."""
import argparse,gc,json,os
from pathlib import Path
import numpy as np
import torch
from rs_project.data import load_data,sha256
from rs_project.personal_rating_refit import arrays,source_hashes
from rs_project.future_rare_refit import stage_entries,original_model,fixed_scores
from rs_project.future_rare import *
from rs_project.rare_candidate import signals
from rs_project.common import weighted_history
from rs_project.submission_bases import full_context
from rs_project.evaluation import write_submission

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=a.out;stage=out/'full';m=json.loads((out/'manifest.json').read_text());c=m['config'];data=load_data('../data');ctx=full_context(data);assert m['fit_interactions']==80621 and m['validation_ndcg20'] is None;assert m['data_hashes']==data.hashes and source_hashes(Path(m['source_root']))==m['source_sha256']
    for p,h in json.loads((out/'input_hashes.json').read_text()).items():assert sha256(p)==h
    for r in m['rankers']:assert sha256(r['checkpoint'])==r['checkpoint_sha256']
    q=torch.load(stage/'head_inputs.pt',map_location='cpu',weights_only=False);raw=[];checks=[]
    for name,serving,prefix,row in stage_entries(data,c,True):
        state=torch.load(stage/(name+'_future.pt'),map_location='cpu',weights_only=True);z,y=future_examples(prefix.histories,data.shape[1]);np.testing.assert_array_equal(z,state['z'].numpy());proof=json.loads((out/'future/audit.json').read_text());assert proof['status']=='passed' and '3090' in proof['gpu'];assert sha256(Path(__file__).resolve().parents[1]/'rs_project/future_rare.py')==proof['source_sha256'];s=np.load(stage/(name+'_future.npy'));assert sha256(stage/(name+'_future.npy'))==proof['artifacts'][name+'_future.npy'];f=correction_features(s,~prefix.seen&prefix.active[None],row['users'],row['items']);checks.append(dict(fold=name,future_prefix_matrix_exact=True,checkpoint_scores_verified_by_cuda3090_replay=True))
        if serving:serving_score=s;serving_row=row;served=f
        else:raw.append(f)
        del state,z,y;gc.collect();torch.cuda.empty_cache()
    raw=np.concatenate(raw).astype(np.float64);np.testing.assert_array_equal(raw.mean(0),q['extra_mean']);np.testing.assert_array_equal(raw.std(0).clip(1e-8),q['extra_std']);np.testing.assert_array_equal(np.clip((served.astype(np.float64)-q['extra_mean'])/q['extra_std'],-10,10).astype(np.float32),q['outer_extra'][q['outer_mask']].numpy());assert len(q['users'])==3660
    for k in ['outer','outer_mask','outer_context','outer_extra','outer_new_pop']:q[k]=q[k].cuda()
    bag=[]
    for seed in c['seeds']:
        parent,_=original_model(c,True,seed,data.shape[0]);corr=RareCorrection().cuda();corr.load_state_dict(torch.load(stage/f'correction_seed{seed}.pt',map_location='cuda',weights_only=True)['state'])
        with torch.no_grad():before=parent(q['outer'],q['outer_mask'],torch.arange(data.shape[0],device='cuda'),q['outer_context']);delta=corr(q['outer_extra'],q['outer_context'],q['outer_new_pop']);allowed=(q['outer_new_pop']>=1)&(q['outer_new_pop']<=5);assert (delta[~allowed]==0).all();bag.append((before+delta).cpu().numpy())
    values=np.mean(bag,0);head=np.full(data.shape,-1e6,np.float32);head[q['outer_users'],q['outer_items']]=values[q['outer_mask'].cpu().numpy()];np.testing.assert_array_equal(head,np.load(stage/'corrected_head.npy'));mask=q['outer_mask'].cpu().numpy();values-=(values*mask).sum(1,keepdims=True)/mask.sum(1,keepdims=True)
    x=torch.tensor(ctx.x,device='cuda',dtype=torch.float64);recent=torch.tensor(weighted_history(ctx,half_life=20),device='cuda',dtype=torch.float64)
    with torch.no_grad():sig=signals(x,recent)
    for k,v in arrays(stage/'serving_signals.npz').items():np.testing.assert_allclose(sig[k],v,atol=1e-10,rtol=1e-10)
    old=np.zeros(data.shape,bool);old[serving_row['users'],serving_row['items']]=True;pool,union=expansion_pools(serving_score,sig,old,~ctx.seen&ctx.active[None],ctx.x.sum(0));us,it=np.nonzero(union);f,_=expansion_features(ctx,sig,serving_score,us,it);row=arrays(stage/'serving_rows.npz');np.testing.assert_array_equal(us,row['users']);np.testing.assert_array_equal(it,row['items']);np.testing.assert_array_equal(pool[us,it],row['pool']);np.testing.assert_array_equal(f,row['features']);teacher=np.zeros(data.shape,np.float32);teacher[serving_row['users'],serving_row['items']]=values[mask];np.testing.assert_array_equal(teacher[us,it],row['teacher']);assert not row['truth'].any()
    r=torch.load(stage/'extension_inputs.pt',map_location='cpu',weights_only=False);recreated=pack([row],r['mean'],r['std'],r['context_mean'],r['context_std'])
    for k,v in recreated.items():torch.testing.assert_close(v,r['outer'][k],atol=0,rtol=0)
    b={k:v.cuda() for k,v in recreated.items()};b['phi']=phi(b.pop('x'));bag=[]
    for seed in c['seeds']:
        model=Student(data.shape[0],r['init'].cuda());model.load_state_dict(torch.load(stage/f'student_seed{seed}.pt',map_location='cuda',weights_only=True));p=infer_student(model,b);np.testing.assert_array_equal(p[b['old'].cpu().numpy()],b['teacher'].cpu().numpy()[b['old'].cpu().numpy()]);bag.append(p)
    head=dense(np.mean(bag,0),b,data.shape);np.testing.assert_array_equal(head,np.load(stage/'head.npy'));fixed,_=fixed_scores(c,q,ctx,True);score=.5*(.6*q['base']+.4*transform(head,~ctx.seen&ctx.active[None],'rrf'))+.5*fixed;np.testing.assert_array_equal(score,np.load(out/'scores.npy'));ranks=np.argsort(-np.where(~ctx.seen&ctx.active[None],score,-np.inf),axis=1,kind='stable')[:,:20];csvchecks=write_submission(out/'independent_replay.csv',data,ranks,ctx.seen);assert sha256(out/'independent_replay.csv')==sha256(out/'recommendations.csv')
    paths=[out/'manifest.json',out/'scores.npy',out/'recommendations.csv']+list(stage.glob('*.pt'))+list(stage.glob('*.npy'))+list(stage.glob('*.npz'));audit=dict(status='passed',prefix_checks=checks,correction_inputs_and_weights_replayed=True,old_scores_frozen=True,new_candidates_and_features_replayed=True,fullsort_csv_exact=True,checks=csvchecks,artifacts={str(p.resolve()):sha256(p) for p in paths},source_sha256=sha256(__file__))
    (out/'independent_replay_audit.json').write_text(json.dumps(audit,indent=2)+'\n');print('INDEPENDENT_REPLAY_PASSED',csvchecks,flush=True)
if __name__=='__main__':main()
