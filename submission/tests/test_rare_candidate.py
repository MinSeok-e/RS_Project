"""Independent serialized-feature/checkpoint/CSV replay for the submitted extension.

Run on a Slurm GPU node with PYTHONPATH set to the executed source snapshot.
"""
import argparse,gc,json,os
from pathlib import Path
import numpy as np
import torch
from rs_project.rare_candidate import signals,candidate_pools,features,pack_rows,phi,Student,infer,dense
from rs_project.rare_candidate_refit import parent_teacher
from rs_project.personal_rating_refit import arrays,historical
from rs_project.data import load_data,sha256
from rs_project.common import weighted_history
from rs_project.submission_bases import full_context
from rs_project.ensemble import transform
from rs_project.evaluation import write_submission


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=a.out;m=json.loads((out/'manifest.json').read_text());c=m['config'];data=load_data('../data');ctx=full_context(data);assert m['fit_interactions']==len(data.users)==80621 and m['validation_ndcg20'] is None
    for path,h in json.loads((out/'input_hashes.json').read_text()).items():assert sha256(path)==h
    for name,h in m['source_sha256'].items():assert sha256(Path(m['source_root'])/name)==h
    q=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False);meta=json.loads((Path(c['historical_features'])/'features.json').read_text());rows=[arrays(out/(e['fold']+'_rows.npz')) for e in meta['checks']];served=arrays(out/'serving_rows.npz');raw=np.concatenate([r['features'] for r in rows]);stats=np.concatenate([r['context'] for r in rows])
    np.testing.assert_array_equal(raw.mean(0),q['mean']);np.testing.assert_array_equal(raw.std(0).clip(.001),q['std']);np.testing.assert_array_equal(stats.mean(0),q['context_mean']);np.testing.assert_array_equal(stats.std(0).clip(.001),q['context_std'])
    for name,rr in [('train',rows),('outer',[served])]:
        rep=pack_rows(rr,q['mean'],q['std'],q['context_mean'],q['context_std'])
        for key,value in rep.items():torch.testing.assert_close(value,q[name][key],atol=0,rtol=0)
    xx=q['train']['x'][q['train']['old']].double().cuda();z=torch.cat([torch.ones(len(xx),1,device='cuda',dtype=torch.float64),xx,xx.square().clamp_max(16)/4],1);y=q['train']['teacher'][q['train']['old']].double().cuda();w=torch.linalg.solve(z.T@z+torch.eye(z.shape[1],device='cuda',dtype=z.dtype),z.T@y).float().cpu();torch.testing.assert_close(w,q['init'],atol=1e-6,rtol=1e-6)
    del raw,stats,xx,z,y;gc.collect();torch.cuda.empty_cache()
    full=arrays(Path(c['parent_feature_cache'])/'full_features.npz');old=arrays(Path(c['parent_feature_cache'])/'training_features.npz');flat=historical(data,Path(c['historical_features']));flat['features']=old['features'];t,o,tm,om=parent_teacher(data,c,Path(c['parent_full']),flat,full,meta)
    # Verify all archived centered teacher values, including newly labeled final queries.
    for fi,r in enumerate(rows):
        original=arrays(Path(c['historical_features'])/(meta['checks'][fi]['fold']+'.npz'));dense_teacher=np.zeros(data.shape,np.float32);s=slice(fi*data.shape[0],(fi+1)*data.shape[0]);dense_teacher[original['users'],original['items']]=t[s][tm[s]];np.testing.assert_array_equal(dense_teacher[r['users'],r['items']],r['teacher'])
    dense_teacher=np.zeros(data.shape,np.float32);dense_teacher[full['users'],full['items']]=o[om];np.testing.assert_array_equal(dense_teacher[served['users'],served['items']],served['teacher'])
    del t,o,flat,old,rows;gc.collect();torch.cuda.empty_cache()
    with torch.no_grad():ss=signals(torch.tensor(ctx.x,device='cuda',dtype=torch.float64),torch.tensor(weighted_history(ctx,half_life=20),device='cuda',dtype=torch.float64))
    for key,value in arrays(out/'serving_signals.npz').items():np.testing.assert_allclose(ss[key],value,atol=1e-10,rtol=1e-10)
    oldpool=np.zeros(data.shape,bool);oldpool[full['users'],full['items']]=True;pool,union=candidate_pools(ss,oldpool,~ctx.seen&ctx.active[None],ctx.x.sum(0));us,it=np.nonzero(union);np.testing.assert_array_equal(us,served['users']);np.testing.assert_array_equal(it,served['items']);np.testing.assert_array_equal(pool[us,it],served['pool']);f,_=features(ctx,ss,us,it);np.testing.assert_array_equal(f,served['features']);assert not (union&ctx.seen).any()
    b={k:v.cuda() for k,v in q['outer'].items()};b['phi']=phi(b.pop('x'));bag=[]
    for seed in c['fit']['seeds']:
        model=Student(data.shape[0],q['init'].cuda());model.load_state_dict(torch.load(out/'full_heads'/f'seed{seed}.pt',map_location='cuda',weights_only=True));prediction=infer(model,b);np.testing.assert_array_equal(prediction[b['old'].cpu().numpy()],b['teacher'].cpu().numpy()[b['old'].cpu().numpy()]);bag.append(prediction)
    head=dense(np.mean(bag,0),b,data.shape);np.testing.assert_array_equal(head,np.load(out/'head.npy'));score=.6*q['base']+.4*transform(head,~ctx.seen&ctx.active[None],'rrf');np.testing.assert_array_equal(score,np.load(out/'scores.npy'));masked=np.where(~ctx.seen&ctx.active[None],score,-np.inf);ranks=np.argsort(-masked,axis=1,kind='stable')[:,:20];checks=write_submission(out/'independent_replay.csv',data,ranks,ctx.seen);assert sha256(out/'independent_replay.csv')==sha256(out/'recommendations.csv')
    artifacts=[out/'prepared.pt',out/'head.npy',out/'scores.npy',out/'recommendations.csv']+list(out.glob('*_rows.npz'))+list((out/'full_heads').glob('*.pt'));report=dict(status='passed',checkpoint_scores_exact=True,teacher_replay_exact=True,features_candidates_normalization_projection_checked=True,fullsort_csv_exact=True,checks=checks,artifacts={str(p.resolve()):sha256(p) for p in artifacts},verifier_sha256=sha256(__file__),gpu=torch.cuda.get_device_name());(out/'independent_replay_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='artifacts'}),flush=True)

if __name__=='__main__':main()
