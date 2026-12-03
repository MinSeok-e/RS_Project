"""Replay the frozen selected ensemble and export three fully refitted submissions."""
import argparse,gc,json,os,subprocess,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,torch
from threadpoolctl import threadpool_limits
from .data import load_data,sha256
from .evaluation import topk,ranking_metrics,write_submission
from .top3_teacher import setup,dump
from .top3_smoothing import rrf
ROOT=Path('report/submit_top3_20261203');PARENT=Path('results/objective_bag_20261130_v88')
HEADS={471:'report/round471/full/old108_control/standalone.npz',506:'report/round506/full/mean1_k16/standalone.npz',556:'report/round556/full/imputed128_ep20/standalone.npz',620:'report/round620/full/mlp_control/standalone.npz','icl514':'report/round514/full/legacy60_query16384/standalone.npz','icl525':'report/round525/full/allqueries_pos2_est2/standalone.npz','icl567real':'report/round567/full/legacy60_real12/standalone.npz','icl567permuted':'report/round567/full/legacy60_permuted12/standalone.npz','icl581':'report/round581/full/query_allpos_neg3/standalone.npz','icl607':'report/round607/full/within_top50/standalone.npz',669:'report/round669/full/deepset_idcg/standalone.npz','mitra726':'report/round726/full/user16_near64_ctx1024/standalone.npz','mitra684':'report/round684/full/legacy60_ctx2048/standalone.npz'}
VERSIONS={90:(727,'mitra726','score_z',.2,'Hybrid_Mitra_User16_Context1024'),91:(670,669,'score_z',.2,'Hybrid_DeepSets_IDCG_TwoFoundations'),92:(685,'mitra684','rrf',.1,'Hybrid_Mitra_Context2048')}
def loadhead(stage,name):
    if stage=='validation':path=Path(HEADS[name])
    else:
        folder=ROOT/stage/(f'head{name}_ampere' if name==620 else f'head{name}_exact' if name==556 else f'head{name}' if isinstance(name,int) else name);a=json.loads((folder/'complete.json').read_text());assert a['status']=='passed' and a['checkpoint_exact'];path=folder/'head.npz'
    return np.load(path)['scores']
def reorder(base,head,u,i,method,alpha):
    counts=np.bincount(u,minlength=610);width=int(counts.max());starts=np.r_[0,np.cumsum(counts)[:-1]];col=np.arange(len(u))-starts[u];items=np.zeros((610,width),np.int64);mask=np.zeros_like(items,bool);items[u,col]=i;mask[u,col]=True
    for user in range(610):assert np.all(np.diff(items[user,mask[user]])>0)
    ims=torch.tensor(items,device='cuda');ms=torch.tensor(mask,device='cuda');users=torch.arange(610,device='cuda')[:,None].expand_as(ims);baseline=torch.tensor(base,device='cuda');packed=baseline.gather(1,ims);hp=torch.tensor(head,device='cuda').gather(1,ims);sortedvalues=torch.sort(packed.masked_fill(~ms,-torch.inf),dim=1,descending=True,stable=True).values;valid=torch.arange(width,device='cuda')[None]<torch.tensor(counts,device='cuda')[:,None]
    def norm(x):
        if method=='score_z':
            mean=(x*ms).sum(1,keepdim=True)/ms.sum(1,keepdim=True);var=((x-mean).square()*ms).sum(1,keepdim=True)/ms.sum(1,keepdim=True);return (x-mean)/var.sqrt().clamp_min(1e-8)
        order=torch.argsort(x.masked_fill(~ms,-torch.inf),dim=1,descending=True,stable=True);rank=torch.empty_like(order);rank.scatter_(1,order,torch.arange(width,device='cuda')[None].expand_as(order));return 1/(61+rank.double())
    order=torch.argsort(((1-alpha)*norm(packed)+alpha*norm(hp)).masked_fill(~ms,-torch.inf),dim=1,descending=True,stable=True);ordered=ims.gather(1,order);s=baseline.clone();s[users[valid],ordered[valid]]=sortedvalues[valid];result=s.cpu().numpy()
    for user in range(610):np.testing.assert_array_equal(np.sort(result[user,i[u==user]]),np.sort(base[user,i[u==user]]))
    return result

def checked(stage,number,score,seen,d,out):
    ranks=topk(score,seen,seen.any(0));eligible=~seen&seen.any(0)[None];np.testing.assert_array_equal(ranks,np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20])
    if stage=='validation':
        expected=np.load(f'report/round{number}/predictions.npz');np.testing.assert_array_equal(score,expected['scores']);np.testing.assert_array_equal(ranks,expected['rankings']);met,per=ranking_metrics(ranks,d.targets());np.testing.assert_allclose(np.asarray([v['ndcg'] for v in per]),expected['ndcg'],rtol=0,atol=1e-14)
    np.savez_compressed(out/f'round{number}.npz',scores=score,rankings=ranks);print('CHAIN',stage,number,flush=True)

def shared():
    d=load_data('../data');pa=json.loads((PARENT/'independent_replay_audit.json').read_text())
    for stage in ['validation','full']:
        out=ROOT/stage/'chain';out.mkdir(parents=True,exist_ok=False);full=stage=='full';path=PARENT/'scores.npy' if full else PARENT/'validation/predictions.npz';assert sha256(path)==pa['artifacts'][str(path.resolve())];s=np.load(path) if full else np.load(path)['scores'];z=np.load(ROOT/'full/features120.npz' if full else 'report/round469/features.npz');u,i=z['outer_users'],z['outer_items'];expanded=np.load(ROOT/'full/expanded108_exact.npz' if full else 'report/round555/features.npz');eu,ei=expanded['outer_users'],expanded['outer_items'];seen=d.matrix(np.arange(len(d.users)) if full else d.train_rows,dtype=bool)
        for number,head,method,alpha in [(472,471,'score_z',.1),(509,506,'score_z',.1),(534,'icl525','rrf',.1),(560,556,'score_z',.1)]:
            us,it=(eu,ei) if number==560 else (u,i);s=reorder(s,loadhead(stage,head),us,it,method,alpha);checked(stage,number,s,seen,d,out)
        vals=[]
        for name in ['icl514','icl525','icl567real','icl567permuted']:
            v=loadhead(stage,name)[u,i];a=np.empty_like(v)
            for user in range(610):
                ix=np.flatnonzero(u==user);a[ix]=(v[ix]-v[ix].mean())/v[ix].std().clip(1e-8)
            vals.append(a)
        h=np.full(d.shape,-1e6,np.float64);h[u,i]=np.mean(vals,0)
        if not full:np.testing.assert_array_equal(h,np.load('report/round578/full/tabicl_four/standalone.npz')['scores'])
        np.savez_compressed(out/'bag578.npz',scores=h);s=reorder(s,h,u,i,'rrf',.1);checked(stage,579,s,seen,d,out);s=reorder(s,loadhead(stage,'icl581'),u,i,'rrf',.1);checked(stage,582,s,seen,d,out)
        keep=np.zeros(len(u),bool);teacher=z['outer_x'][:,117]
        for user in range(610):
            ix=np.flatnonzero(u==user);keep[ix[np.argsort(-teacher[ix],kind='stable')[:50]]]=True
        s=reorder(s,loadhead(stage,'icl607'),u[keep],i[keep],'rrf',.1);checked(stage,608,s,seen,d,out)
        active=seen.any(0);eligible=~seen&active[None];br=rrf(s,eligible);t=(61*br)[:,active].copy();t[seen[:,active]]=1.
        with threadpool_limits(limits=2):
            mean=t.mean(0);center=t-mean;_,vec=np.linalg.eigh(center@center.T);basis=vec[:,-256:];np.savez_compressed(out/'smoothing618.npz',basis=basis,mean=mean,active=active,seen_value=np.asarray(1.));reconstructed=basis@(basis.T@center)+mean;saved=np.load(out/'smoothing618.npz');np.testing.assert_array_equal(reconstructed,saved['basis']@(saved['basis'].T@(t-saved['mean']))+saved['mean'])
        h=np.full(d.shape,-1e6,np.float64);h[:,active]=reconstructed;s=.95*br+.05*rrf(h,eligible);checked(stage,618,s,seen,d,out);s=reorder(s,loadhead(stage,620),u,i,'rrf',.1);checked(stage,621,s,seen,d,out);dump(out/'complete.json',dict(status='passed',full_interactions=80621 if full else None,selected_validation_replay_exact=not full,source_sha256=sha256(__file__),artifacts={str(p):sha256(p) for p in out.glob('*.npz')}))
        del s,z,expanded,h;gc.collect();torch.cuda.empty_cache()

def version(number):
    r,head,method,alpha,keyword=VERSIONS[number];d=load_data('../data');out=Path(f'results/top3_20261203_v{number}');out.mkdir(parents=True,exist_ok=False);selected=json.loads(Path(f'report/round{r}/results.json').read_text())['ndcg20'];inputs={}
    for stage in ['validation','full']:
        folder=ROOT/stage/'chain';a=json.loads((folder/'complete.json').read_text());assert a['status']=='passed';path=folder/'round621.npz';assert sha256(path)==a['artifacts'][str(path)];base=np.load(path)['scores'];z=np.load(ROOT/'full/features120.npz' if stage=='full' else 'report/round469/features.npz');h=loadhead(stage,head);s=reorder(base,h,z['outer_users'],z['outer_items'],method,alpha);np.testing.assert_array_equal(s,reorder(np.load(path)['scores'],loadhead(stage,head),z['outer_users'],z['outer_items'],method,alpha));seen=d.matrix(np.arange(len(d.users)) if stage=='full' else d.train_rows,dtype=bool);ranks=topk(s,seen,seen.any(0));np.testing.assert_array_equal(ranks,np.argsort(-np.where(~seen&seen.any(0)[None],s,-np.inf),axis=1,kind='stable')[:,:20]);inputs[str(path.resolve())]=sha256(path)
        if stage=='validation':
            original=np.load(f'report/round{r}/predictions.npz');np.testing.assert_array_equal(s,original['scores']);np.testing.assert_array_equal(ranks,original['rankings']);metric,_=ranking_metrics(ranks,d.targets());assert abs(metric['ndcg@20']-selected)<1e-14;np.savez_compressed(out/'validation.npz',scores=s,rankings=ranks);dump(out/'extraction_audit.json',dict(status='passed',ndcg20=metric['ndcg@20'],chain_scores_exact=True,selected_top20_exact=True))
        else:
            np.save(out/'scores.npy',s);check=write_submission(out/'recommendations.csv',d,ranks,seen);write_submission(out/'replay.csv',d,topk(np.load(out/'scores.npy'),seen,seen.any(0)),seen);assert sha256(out/'recommendations.csv')==sha256(out/'replay.csv');dump(out/'full_audit.json',dict(status='passed',fit_interactions=len(d.users),historical_queries=3660,checkpoint_replay=True,csv=check,no_independent_old_holdout_evaluation=True))
    source=Path(__file__).resolve().parents[1];sources={str(p.relative_to(source)):sha256(p) for p in (source/'rs_project').glob('top3_*.py')};parents=json.loads((PARENT/'manifest.json').read_text());rankers=list(parents['rankers']);required={'head471','head506','head556_exact','head620_ampere','icl514','icl525','icl567real','icl567permuted','icl581','icl607','expanded_prepare','chain'};required.update({'head669',*[f'pfn646fold{f}' for f in range(5)],*[f'icl530fold{f}' for f in range(5)]} if number==91 else {str(head)});rankers += [dict(checkpoint=str(p.resolve()),checkpoint_sha256=sha256(p)) for p in (ROOT/'full').rglob('*') if p.is_file() and p.relative_to(ROOT/'full').parts[0] in required and (p.suffix in ['.pt','.pth','.pkl'] or p.name.startswith('context') or p.name.startswith('teacher') or p.name.startswith('seed'))];m=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=sources,stage_sources=[dict(source_root=parents['source_root'],source_sha256=parents['source_sha256']),*parents['stage_sources']],rankers=rankers,data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=selected,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=dict(version=number,selected_round=r,head=str(head),method=method,alpha=alpha,keyword=keyword),root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters={'keyword':keyword},checks=check)});dump(out/'manifest.json',m);dump(out/'input_hashes.json',inputs);dump(out/'independent_replay_audit.json',dict(status='passed',full_checkpoint_replay=True,validation_chain_exact=True,full_csv_replay_exact=True,artifacts={str(p.resolve()):sha256(p) for p in out.iterdir() if p.is_file()}));print('READY',number,selected,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--shared',action='store_true');ap.add_argument('--version',type=int);a=ap.parse_args();setup();shared() if a.shared else version(a.version)
