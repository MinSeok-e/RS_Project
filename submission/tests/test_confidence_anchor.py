"""Replay teacher provenance, frozen parents, rankings, DCG and full CSV."""
import argparse,csv,gc,json,os
from pathlib import Path
import numpy as np
import torch
from rs_project.data import load_data,sha256
from rs_project.confidence_anchor import KINDS,MODES,Residual,auxiliary,raw_jacobian,confidence
from rs_project.confidence_anchor_refit import load_inputs,teacher_for
from rs_project.served_population_refit import parent_state
from rs_project.served_population import predict
from rs_project.future_rare_refit import fixed_scores
from rs_project.submission_bases import full_context
from rs_project.rerank import context
from rs_project.ensemble import transform
from rs_project.io_utils import dump

def check_jacobian(model):
    model=model.double()
    z=torch.linspace(-1,1,2*3*49,device='cuda',dtype=torch.float64).reshape(2,3,49).requires_grad_(True)
    ctx=torch.linspace(-.5,.5,28,device='cuda',dtype=torch.float64).reshape(2,14)
    raw=model.output(torch.nn.functional.elu(model.mix(torch.nn.functional.elu(model.embed(z)+model.context(ctx)[:,None])))).squeeze(-1)
    actual=raw_jacobian(model,z,ctx)
    expected=torch.autograd.grad(raw.sum(),z,create_graph=True)[0]
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
    params=[model.embed.weight,model.mix.weight,model.output.weight]
    g1=torch.autograd.grad(actual.square().sum(),params,retain_graph=True)
    g2=torch.autograd.grad(expected.square().sum(),params)
    for a,b in zip(g1,g2):torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;out=a.out;manifest=json.loads((out/'manifest.json').read_text());c=manifest['config'];d=load_data('../data');assert d.hashes==manifest['data_hashes'];artifacts={};checks=[]
    for mode,n in [('aux_rating4',1),('aux_ordinal9',9)]:
        rating=np.arange(1,11,dtype=np.float32)/10;logit=np.linspace(-2,2,10*n).reshape(10,n);target=rating[:,None]>=.8 if n==1 else rating[:,None]>np.arange(1,10,dtype=np.float32)[None]/10;expected=(np.logaddexp(0,logit)-target*logit).mean(1);actual=auxiliary(torch.tensor(logit),torch.tensor(rating),mode);np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=0)
    for full in [False,True]:
        stage=out/('full' if full else 'validation');q,qp=load_inputs(c,full);ctx=full_context(d) if full else context(d,d.train_rows,d.valid_rows);eligible=~ctx.seen&ctx.active[None];fixed,_=fixed_scores(c,q,ctx,full);reference=np.load(Path(c['parent_reference_full'])/'scores.npy') if full else np.load(c['reference_parent'])['scores'];values=[];proofs={};teacher_values=[]
        for seed in c['seeds']:
            teacher,paths,proof=teacher_for(c,q,full,seed);proofs[seed]=proof
            if not full:np.testing.assert_array_equal(teacher.cpu().numpy(),np.load(f'report/round77/oof_binary/teacher_seed{seed}.npy'))
            teacher_values.append(teacher)
        precision=confidence(torch.stack(teacher_values),q["mask"]);torch.testing.assert_close(precision,torch.load(stage/"confidence.pt",map_location="cuda",weights_only=True),atol=0,rtol=0);artifacts[str((stage/"confidence.pt").resolve())]=sha256(stage/"confidence.pt")
        tn=torch.stack(teacher_values).double().cpu().numpy();mn=q["mask"].cpu().numpy();count=mn.sum(1,keepdims=True);center=(tn-(tn*mn).sum(2,keepdims=True)/count[None])*mn;vn=center.var(0);pn=(1+vn/np.maximum((vn*mn).sum(1,keepdims=True)/count,1e-8))**-1*mn;pn/=np.maximum((pn*mn).sum(1,keepdims=True)/count,1e-8);np.testing.assert_allclose(precision.cpu(),pn,atol=2e-5,rtol=2e-5);del teacher_values,precision,tn,mn,center,vn,pn
        for kind in KINDS:
            bag=[]
            for seed in c['seeds']:
                path=stage/kind/f'seed{seed}.pt';ck=torch.load(path,map_location='cuda',weights_only=True);assert ck['teacher_proof']==proofs[seed];parent,_=parent_state(c,full,seed);model=Residual(d.shape[0],MODES[kind],parent).cuda();model.load_state_dict(ck['state'])
                for k,v in model.parent.state_dict().items():torch.testing.assert_close(v,parent[k],atol=0,rtol=0)
                bag.append(predict(model,q));artifacts[str(path.resolve())]=sha256(path)
                x=q['outer'][:4];mask=q['outer_mask'][:4];user=torch.arange(4,device='cuda');context4=q['outer_context'][:4]
                with torch.no_grad():
                    expected=model(x,mask,user,context4);perm=torch.arange(x.shape[1]-1,-1,-1,device='cuda');reordered=model(x[:,perm],mask[:,perm],user,context4)[:,perm];torch.testing.assert_close(expected,reordered,atol=1e-5,rtol=1e-6)
                if kind=="categorical_crps":
                    logits=torch.linspace(-2,2,100,device="cuda",dtype=torch.float64).reshape(10,10).requires_grad_(True);rating=torch.arange(1,11,device="cuda",dtype=torch.float32)/10;actual=auxiliary(logits,rating,"categorical_crps");grad=torch.autograd.grad(actual.sum(),logits)[0].cpu().numpy();ln=logits.detach().cpu().numpy();pn=np.exp(ln-ln.max(1,keepdims=True));pn/=pn.sum(1,keepdims=True);diff=pn.cumsum(1)[:,:9]-(np.arange(10)[:,None]<=np.arange(9)[None]);dp=np.c_[np.cumsum(diff[:,::-1],axis=1)[:,::-1]*(4/9),np.zeros(10)];np.testing.assert_allclose(actual.detach().cpu(),2*np.mean(diff**2,1),atol=1e-12,rtol=1e-12);np.testing.assert_allclose(grad,pn*(dp-(dp*pn).sum(1,keepdims=True)),atol=1e-12,rtol=1e-12)
                check_jacobian(model)
                del model,parent;gc.collect();torch.cuda.empty_cache()
            head=np.mean(bag,0);np.testing.assert_array_equal(head,np.load(stage/kind/'head.npy'));values.append(.5*(.6*q['base']+.4*transform(head,eligible,'rrf'))+.5*fixed)
        score=.5*reference+.5*np.mean(values,0);np.testing.assert_array_equal(score,np.load(stage/'scores.npy'));rank=np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20];assert not ctx.seen[np.arange(d.shape[0])[:,None],rank].any();assert ctx.active[rank].all()
        if not full:
            with np.load(c['reference']) as z:np.testing.assert_array_equal(score,z['scores']);np.testing.assert_array_equal(rank,z['rankings']);expected=z['ndcg']
            ndcg=[];discount=1/np.log2(np.arange(2,22))
            for u,t in enumerate(d.targets()):
                target=set(t);ndcg.append(sum(discount[j] for j,i in enumerate(rank[u]) if i in target)/discount[:min(len(target),20)].sum())
            np.testing.assert_allclose(ndcg,expected,atol=1e-14,rtol=0);assert abs(np.mean(ndcg)-c['selected_validation_ndcg20'])<1e-12
        else:
            np.testing.assert_array_equal(score,np.load(out/'scores.npy'))
            with (out/'recommendations.csv').open() as f:rows=list(csv.DictReader(f))
            assert len(rows)==588
            for row,uid,ident in zip(rows,d.test_users,d.test_ids):
                movies=list(map(int,row['recommendations'].split()));assert int(row['id'])==ident and len(set(movies))==20 and movies==d.item_ids[rank[uid]].tolist()
            for name in ['scores.npy','recommendations.csv']:artifacts[str((out/name).resolve())]=sha256(out/name)
        artifacts[str((stage/'scores.npy').resolve())]=sha256(stage/'scores.npy');checks.append(dict(stage=stage.name,teacher_folds=6 if full else 5,exact_checkpoint_score_replay=True,independent_fullsort=True,queries=len(q['users'])));del q,values,score,fixed,reference,bag;gc.collect();torch.cuda.empty_cache()
    for path,h in json.loads((out/'input_hashes.json').read_text()).items():assert sha256(path)==h
    dump(out/'independent_replay_audit.json',dict(status='passed',checks=checks,full_csv_rows=588,no_fullfit_holdout_evaluation=True,artifacts=artifacts));print('INDEPENDENT_REPLAY_PASSED',flush=True)
if __name__=='__main__':main()
