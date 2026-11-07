"""Fixed RLAE/DEQL features and four user-bootstrap contextual linear heads.

Validation extraction uses only historical training queries. Final fitting adds
the last historical query and all provided interactions; it has no holdout score.
"""
import argparse,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .data import load_data,sha256
from .rerank import context
from .submission_bases import full_context
from .context_models import ContextLinear,descriptors
from .context_refit import stats_for,linear_prediction
from .linear_ae_features import features
from .personal_rating_refit import arrays,historical,prepare,source_hashes
from .ensemble import transform
from .evaluation import topk,ranking_metrics,write_submission
from .io_utils import dump

def make_model(n_users,c):
    if c.get("mapped_kind"):
        from .mapped_linear import MappedLinear
        return MappedLinear(n_users,c["mapped_kind"]).cuda()
    return ContextLinear(n_users,48,14,True).cuda()

def fit_heads(data,flat,full,stats,served,c,out,reference=None):
    out.mkdir()
    q=prepare(flat,full);cm=stats.mean(0);cs=stats.std(0).clip(.001)
    cx=torch.as_tensor(np.clip((stats-cm)/cs,-5,5),device='cuda')
    co=torch.as_tensor(np.clip((served-cm)/cs,-5,5),device='cuda')
    users=torch.as_tensor(flat['users'],device='cuda');scores=[]
    for seed in c['seeds']:
        torch.manual_seed(seed)
        m=make_model(data.shape[0],c)
        opt=torch.optim.Adam(m.parameters(),lr=c['learning_rate'])
        rng=np.random.default_rng(seed)
        counts=np.bincount(rng.integers(0,data.shape[0],data.shape[0]),minlength=data.shape[0])
        qw=torch.as_tensor(counts[flat['users']],device='cuda',dtype=torch.float32)
        if c.get('ndcg_query_weight'):qw*=q['truth'].sum(1)/q['idcg']
        for ep in range(c['epochs']):
            pred=m(q['train'],q['mask'],users,cx);mass=q['truth'].sum(1)
            if c.get('objective')=='independent':
                neg=q['mask']&~q['truth'].bool();ln=torch.logsumexp(pred.masked_fill(~neg,-1e4),dim=1)
                per=(torch.nn.functional.softplus(ln[:,None]-pred)*q['truth']).sum(1)/mass.clamp_min(1e-8)
            else:per=-(torch.log_softmax(pred,dim=1)*q['truth']).sum(1)/mass.clamp_min(1e-8)
            if c.get('mapped_kind')=='smoothing':per=.95*per+.05*(-torch.log_softmax(pred,dim=1)*q['mask']).sum(1)/q['mask'].sum(1)
            loss=(per*qw*(mass>0)).sum()/(qw*(mass>0)).sum()+m.penalty(c)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        m.eval()
        score=linear_prediction(m,q,co,data.shape,full)
        ck=out/f'bootstrap{seed}.pt'
        torch.save(dict(state_dict=m.cpu().state_dict(),mean=q['mean'],std=q['std'],context_mean=cm,context_std=cs,seed=seed,bootstrap_counts=counts,epochs=c['epochs'],mapped_kind=c.get('mapped_kind')),ck)
        replay=make_model(data.shape[0],c)
        replay.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict'])
        replay.eval()
        np.testing.assert_array_equal(linear_prediction(replay,q,co,data.shape,full),score)
        if reference:
            if c.get('validation_checkpoint_pattern'):
                old=torch.load(Path(reference)/c['validation_checkpoint_pattern'].format(seed=seed),map_location='cpu',weights_only=False)
                for key,value in m.state_dict().items():np.testing.assert_array_equal(value.numpy(),old['state_dict'][key].numpy())
                np.testing.assert_array_equal(q['mean'],old['mean']);np.testing.assert_array_equal(q['std'],old['std'])
            else:
                old=arrays(Path(reference)/f'both{seed}_head_best_predictions.npz')
                np.testing.assert_array_equal(score,old['scores'])
        scores.append(score)
        del m,replay,opt;torch.cuda.empty_cache()
        print('HEAD',out.name,seed,flush=True)
    return np.mean(scores,axis=0)

def combine(shared,head,ctx,c):
    eligible=~ctx.seen&ctx.active[None]
    return (1-c['head_weight'])*transform(shared,eligible,'rrf')+c['head_weight']*transform(head,eligible,'rrf')

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True,exist_ok=False);c=json.loads(a.config.read_text());data=load_data('../data')
    assert data.summary()['split_sha256']=='d5aecc2fc6b2c8b991afc65bbdc1c88e63254f51ac9b5d8a0ce68ebc139f23c7'
    root=Path(c['historical_features']);meta=json.loads((root/'features.json').read_text())
    parent=Path(c['parent_full']);pm=json.loads((parent/'context/manifest.json').read_text())
    assert pm['data_hashes']==data.hashes and pm['fit_interactions']==len(data.users)
    assert json.loads((parent/'full_audit.json').read_text())['status']=='passed'
    inputs=[a.config,parent/'training_features.npz',parent/'full_features.npz',parent/'context_features.npz',parent/'residual_mean.npy',Path(c['v24_scores'])]
    inputs+=list(root.glob('*.npz'))+[root/'features.json']
    inputs+=list(Path(c['validation_heads']).glob('*.pt'))
    dump(a.out/'input_hashes.json',{str(path.resolve()):sha256(path) for path in inputs})
    with threadpool_limits(limits=2):
        # Rebuild added validation features, then retrain the extracted fixed recipe.
        ctx=context(data,data.train_rows,data.valid_rows);outer=arrays(root/'outer.npz')
        added,names=features(ctx,outer['users'],outer['items'])
        np.testing.assert_array_equal(added,outer['features'][:,36:])
        stats=stats_for(data,meta);assert len(stats)==3660
        flat=historical(data,root,include_last=False)
        assert len(flat['users'])==3050
        head=fit_heads(data,flat,outer,stats[:3050],descriptors(ctx),c,a.out/'validation_replay',c['validation_heads'])
        score=combine(arrays(c['validation_shared'])['scores'],head,ctx,c)
        ref=arrays(c['validation_ensemble']);np.testing.assert_array_equal(score,ref['scores'])
        ranks=topk(score,ctx.seen,ctx.active);np.testing.assert_array_equal(ranks,ref['rankings'])
        metric=ranking_metrics(ranks,data.targets())[0]['ndcg@20']
        assert abs(metric-c['selected_validation_ndcg20'])<1e-12 and metric>=.26678
        dump(a.out/'extraction_audit.json',dict(status='passed',exact_retraining=True,exact_features=True,exact_top20=True,ndcg20=metric))
        # Full refit: previous full-data base features plus fold-local new features.
        ctx=full_context(data);full=arrays(parent/'full_features.npz')
        added,names=features(ctx,full['users'],full['items'])
        full['features']=np.concatenate((full['features'],added),axis=1)
        flat=historical(data,root);old=arrays(parent/'training_features.npz')
        for key in ['groups','labels','users','counts']:np.testing.assert_array_equal(flat[key],old[key])
        np.testing.assert_array_equal(flat['features'][:,21:36],old['features'][:,21:36])
        flat['features'][:,:36]=old['features']
        assert flat['features'].shape[1]==48 and len(flat['users'])==3660
        np.savez_compressed(a.out/'full_features.npz',**full)
        np.savez_compressed(a.out/'training_features.npz',**{k:flat[k] for k in ['features','labels','groups','users','counts']})
        head=fit_heads(data,flat,full,stats,descriptors(ctx),c,a.out/'full_heads')
        np.save(a.out/'head.npy',head)
        eligible=~ctx.seen&ctx.active[None]
        v24=Path(c['v24_scores']);vm=json.loads(v24.with_name('manifest.json').read_text())
        assert vm['data_hashes']==data.hashes and vm['fit_interactions']==len(data.users) and sha256(v24)==vm['root_scores_sha256']
        shared=.9*transform(np.load(v24),eligible,'rrf')+.1*transform(np.load(parent/'residual_mean.npy'),eligible,'rrf')
        score=combine(shared,head,ctx,c);np.save(a.out/'scores.npy',score)
        checks=write_submission(a.out/'recommendations.csv',data,topk(score,ctx.seen,ctx.active),ctx.seen)
        write_submission(a.out/'replay.csv',data,topk(np.load(a.out/'scores.npy'),ctx.seen,ctx.active),ctx.seen)
        assert sha256(a.out/'recommendations.csv')==sha256(a.out/'replay.csv')
        source=Path(__file__).resolve().parents[1]
        m=dict(run_id=a.out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),data_hashes=data.hashes,fit_interactions=len(data.users),selected_validation_ndcg20=metric,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,root_scores=str((a.out/'scores.npy').resolve()),root_scores_sha256=sha256(a.out/'scores.npy'),rankers=[dict(checkpoint=str(path.resolve()),checkpoint_sha256=sha256(path)) for path in (a.out/'full_heads').glob('*.pt')],submissions={'hybrid_ensemble':dict(path=str((a.out/'recommendations.csv').resolve()),sha256=sha256(a.out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=checks)})
        dump(a.out/'manifest.json',m)
        dump(a.out/'full_audit.json',dict(status='passed',fit_interactions=len(data.users),historical_queries=3660,checkpoint_replay_exact=True,csv_replay_exact=True,checks=checks,validation_ndcg20=None))
    dump(a.out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID'],manifest=str((a.out/'manifest.json').resolve())))
    print('COMPLETE',a.out,flush=True)
if __name__=='__main__':main()
