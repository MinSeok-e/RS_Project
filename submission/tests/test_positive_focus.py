import numpy as np

def check(ck,epochs):
    trace=ck['balance_trace'];assert len(trace)==epochs
    if ck['branch']=='oof_binary' or ck['kind']=='control':
        assert ck['initial_losses'] is None and all(r['weights']==[1.,1.] for r in trace);return
    initial=ck['initial_losses'].cpu().numpy().astype(float);np.testing.assert_array_equal(initial,trace[0]['task_losses']);moment=np.zeros(2);second=np.zeros(2);weight=np.ones(2)
    for t,row in enumerate(trace,1):
        assert row['epoch']==t;n=np.asarray(row['base_norms']);w=np.asarray(row['weights']);assert (n>=0).all() and np.isfinite(n).all()
        if ck['kind']=='rank_cap':
            np.testing.assert_allclose(w,[1,min(1,n[0]/max(n[1],1e-12))],atol=1e-7,rtol=1e-6);assert w[1]*n[1]<=n[0]+1e-7;continue
        np.testing.assert_allclose(w,weight,atol=3e-6,rtol=1e-6);rate=np.asarray(row['task_losses'])/initial;rate/=rate.mean();target=np.mean(w*n)*rate**1.5;loss=np.abs(w*n-target).sum();np.testing.assert_allclose(loss,row['balancing_loss'],atol=1e-7,rtol=1e-5);g=np.sign(w*n-target)*n;moment=.9*moment+.1*g;second=.999*second+.001*g*g;weight=w-.025*(moment/(1-.9**t))/(np.sqrt(second/(1-.999**t))+1e-8);weight=np.maximum(weight,.001);weight*=2/weight.sum();np.testing.assert_allclose(weight,row['next_weights'],atol=3e-6,rtol=1e-6)

def check_norm_formula():
    import torch
    from rs_project.positive_focus import norm_objective
    weights=torch.tensor([1.3,.7],device='cuda',dtype=torch.float64,requires_grad=True);norms=torch.tensor([.2,.8],device='cuda',dtype=torch.float64);loss=torch.tensor([2.,.6],device='cuda',dtype=torch.float64);initial=torch.tensor([3.,1.],device='cuda',dtype=torch.float64);actual=norm_objective(weights,norms,loss,initial);grad=torch.autograd.grad(actual,weights)[0];w=weights.detach().cpu().numpy();n=norms.cpu().numpy();rate=loss.cpu().numpy()/initial.cpu().numpy();rate/=rate.mean();target=np.mean(w*n)*rate**1.5;np.testing.assert_allclose(actual.detach().cpu(),np.abs(w*n-target).sum(),atol=1e-14,rtol=0);np.testing.assert_allclose(grad.cpu(),np.sign(w*n-target)*n,atol=1e-14,rtol=0)

"""Replay teacher provenance, frozen parents, rankings, DCG and full CSV."""
import argparse,csv,gc,json,os
from pathlib import Path
import numpy as np
import torch
from rs_project.data import load_data,sha256
from rs_project.positive_focus import KINDS,MODES,Residual,auxiliary,raw_jacobian,confidence
from rs_project.positive_focus_refit import load_inputs,teacher_for,linear_component
from rs_project.served_population_refit import parent_state
from rs_project.served_population import predict
from rs_project.future_rare_refit import fixed_scores
from rs_project.submission_bases import full_context
from rs_project.rerank import context
from rs_project.ensemble import transform
from rs_project.io_utils import dump

def check_focused_loss():
    from rs_project.positive_focus import focused_loss
    rng=np.random.default_rng(206);s=rng.normal(size=(2,32));truth=np.zeros((2,32));truth[0,:25]=1;truth[1,[0,3,8]]=1;mask=np.ones((2,32),bool);mask[1,-4:]=False
    def manual(a):
        losses=[]
        for u in range(2):
            positives=np.flatnonzero(truth[u]);chosen=positives[np.argsort(-a[u,positives],kind='stable')[:20]];negative=np.flatnonzero(mask[u]&~truth[u].astype(bool));allowed=np.r_[negative,chosen];losses.append(np.logaddexp.reduce(a[u,allowed])-a[u,chosen].mean())
        return np.array(losses)
    st=torch.tensor(s,device='cuda',requires_grad=True);got=focused_loss(st,torch.tensor(truth,device='cuda'),torch.tensor(mask,device='cuda'));np.testing.assert_allclose(got.detach().cpu(),manual(s),atol=1e-12,rtol=1e-12);grad=torch.autograd.grad(got.sum(),st)[0].cpu().numpy()
    for u,j in [(0,0),(0,23),(0,30),(1,3),(1,31)]:
        a=s.copy();b=s.copy();a[u,j]+=1e-5;b[u,j]-=1e-5;np.testing.assert_allclose(grad[u,j],(manual(a).sum()-manual(b).sum())/2e-5,rtol=1e-6,atol=1e-8)
    excluded=np.argsort(-s[0,:25],kind='stable')[20:];np.testing.assert_array_equal(grad[0,excluded],0);np.testing.assert_array_equal(grad[~mask],0)

def check_lookahead(ck,model,epochs):
    t=ck['lookahead_trace'];hist=t['trajectory'].cpu().numpy();fast=t['before_sync'].cpu().numpy();assert len(hist)==len(fast)==epochs+1
    slow=hist[0].copy();gradient=t['gradients'].cpu().double().numpy();assert len(gradient)==epochs;moment=np.zeros_like(gradient[0]);second=moment.copy()
    for ep in range(1,epochs+1):
        g=gradient[ep-1];moment=.9*moment+.1*g;second=.999*second+.001*g*g;lr=.001*min(ep/10,1);expected=hist[ep-1].astype(float)-lr*(moment/(1-.9**ep))/(np.sqrt(second/(1-.999**ep))+1e-8);np.testing.assert_allclose(fast[ep],expected,atol=3e-6,rtol=3e-6)
        if ep%5==0:slow=.5*fast[ep]+.5*slow;np.testing.assert_array_equal(hist[ep],slow)
        else:np.testing.assert_array_equal(hist[ep],fast[ep])
    np.testing.assert_array_equal(t['slow'].cpu(),slow)
    names=[n for n,p in model.named_parameters() if p.requires_grad];assert names==t['names']
    actual=np.concatenate([model.get_parameter(n).detach().cpu().numpy().reshape(-1) for n in names]);np.testing.assert_array_equal(actual,slow)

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
    check_norm_formula();check_focused_loss()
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
                check(dict(ck,branch=kind,kind="gradnorm"),c["epochs"])
                scales=[r['fixed_ranking_loss_scale'] for r in ck['balance_trace']];assert len(set(scales))==1 and .01<=scales[0]<=100
                check_lookahead(ck,model,c['epochs'])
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
        score=.5*reference+.5*np.mean(values,0);np.testing.assert_array_equal(score,np.load(stage/"neural_scores.npy"));component,_=linear_component(c,d,full)
        cp=Path(c['linear_full'])/stage.name/'model.pt';linear=torch.load(cp,map_location='cpu',weights_only=True);xx=d.matrix(np.arange(len(d.users)) if full else d.train_rows,dtype=np.float32);active=linear['active'];expected=linear['weight'].double().numpy()@xx[:,active].astype(float);np.testing.assert_allclose(component[:,active],expected,atol=1e-4,rtol=1e-4)
        score=.95*score+.05*transform(component,eligible,"rrf");np.testing.assert_array_equal(score,np.load(stage/'scores.npy'));rank=np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20];assert not ctx.seen[np.arange(d.shape[0])[:,None],rank].any();assert ctx.active[rank].all()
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
