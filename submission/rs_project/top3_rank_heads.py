"""Refit only the frozen tree, graph, MLP and DeepSets components; replay checkpoints."""
import argparse,gc,json,os,time,sys
from pathlib import Path
import numpy as np,torch
from .data import load_data,sha256
from .query_tabular import fit_preprocessing
from .neural_ranker import pack
from .top3_teacher import setup,dump
from .objective_bag_refit import ideal_counts,predict
ROOT=Path('report/submit_top3_20261203')
SELECTED={471:('old108_control','report/round469/features.npz','features120.npz'),506:('mean1_k16','report/round469/features.npz','features120.npz'),556:('imputed128_ep20','report/round555/features.npz','expanded108_exact.npz'),620:('mlp_control','report/round469/features.npz','features120.npz'),669:('deepset_idcg','report/round668/features.npz','features132.npz')}
def ideal_cpu(d,full):
    n=np.bincount(d.users[d.train_rows],minlength=610);s=np.stack([np.maximum(2,np.minimum(n-1,(n*f).astype(int))) for f in [.4,.5,.6,.7,.8]]);c=np.minimum(n[None]-s,np.ceil(s*.25).astype(int))
    if full:c=np.vstack([c,np.bincount(d.users,minlength=610)-n])
    return np.r_[0,np.cumsum(1/np.log2(np.arange(2,22)))][np.minimum(c.reshape(-1),20)].astype(np.float32)
def run(which):
    name,vpath,fpath=SELECTED[which];p=json.loads(Path('submission/configs/top3_rank_heads.json').read_text())[str(which)];c=next(v for v in p['methods'] if v['name']==name);d=load_data('../data');start=time.monotonic()
    for stage in ['validation','full']:
        out=ROOT/stage/(f'head{which}_ampere' if which==620 else f'head{which}_exact' if which==556 else f'head{which}');out.mkdir(parents=True,exist_ok=False);old=Path(f'report/round{which}/full')/name;path=Path(vpath) if stage=='validation' else ROOT/'full'/fpath;z=dict(np.load(path));values=[];full=stage=='full';mu=sd=knots=None
        if which==471:
            sys.path.insert(0,'/home/minseok/.local/rs-search-lightgbm-4.6.0');import lightgbm as lgb
            groups=np.bincount(z['groups']);offset=np.r_[0,np.cumsum(groups)[:-1]];positive=np.add.reduceat(z['y'],offset).astype(int);disc=np.r_[0,np.cumsum(1/np.log2(np.arange(2,22)))];w=np.repeat(disc[np.minimum(positive,20)]/ideal_cpu(d,full),groups);ds=lgb.Dataset(z['x'][:,:108],label=z['y'],weight=w,group=groups,free_raw_data=False)
        elif which==620:
            from . import top3_mlp as core
            mu=z['x'].mean(0,dtype=np.float64).astype(np.float32);sd=z['x'].std(0,dtype=np.float64).clip(1e-4).astype(np.float32);x=torch.tensor(((z['x']-mu)/sd).clip(-10,10),device='cuda');ox=torch.tensor(((z['outer_x']-mu)/sd).clip(-10,10),device='cuda');y=torch.tensor(z['y'],device='cuda',dtype=torch.float32);users=torch.tensor(z['groups']%610,device='cuda');ou=torch.tensor(z['outer_users'],device='cuda');ix=core.choose(z,{'sampling':'query','rows':p['memory_rows']},2020);memory,labels,musers=x[ix],y[ix].long(),users[ix];torch.save(dict(indices=ix,memory=memory.cpu(),labels=labels.cpu(),users=musers.cpu(),mean=mu,std=sd),out/'memory.pt')
        else:
            mu,sd,knots=fit_preprocessing(z['x'],bins=4);g=np.bincount(z['groups']);og=np.bincount(z['outer_users'],minlength=610);x,y,mask=pack(z['x'],z['y'],g,int(g.max()),mu,sd);ox,_,om=pack(z['outer_x'],None,og,int(og.max()),mu,sd);x,ox=x.clamp(-10,10),ox.clamp(-10,10);ideal=ideal_counts(d,full)
            if which==506:
                from . import top3_graph as core
                gp=ROOT/'full/graphs.npz' if full else Path('report/round505/graphs.npz');gg=np.load(gp);idx=torch.tensor(gg['indices'].astype(np.int64),device='cuda');weight=torch.tensor(gg['weights'],device='cuda');oi=torch.tensor(gg['outer_indices'].astype(np.int64),device='cuda');ow=torch.tensor(gg['outer_weights'],device='cuda');assert idx.shape[:2]==mask.shape and oi.shape[:2]==om.shape
            else:
                from . import top3_deepset as core
                if which==556:
                    from .top3_expanded_head import Model
                else:
                    from .top3_idcg_head import Model
                core.Model=Model
        for seed in [2020,2021,2022]:
            if which==471:
                cp=out/f'seed{seed}.txt'
                if full:
                    params=dict(objective=c['objective'],metric='None',num_leaves=c['leaves'],min_data_in_leaf=100,lambda_l2=10.,learning_rate=.03,feature_fraction=.8,bagging_fraction=.8,bagging_freq=1,max_bin=127,verbosity=-1,deterministic=True,force_col_wise=True,num_threads=2,seed=seed,objective_seed=seed,label_gain=[0,1],lambdarank_truncation_level=23);m=lgb.train(params,ds,num_boost_round=c['iterations']);m.save_model(str(cp))
                else:cp=old/f'seed{seed}.txt';m=lgb.Booster(model_file=str(cp))
                v=m.predict(z['outer_x'][:,:108],num_threads=2);r=lgb.Booster(model_file=str(cp));np.testing.assert_array_equal(v,r.predict(z['outer_x'][:,:108],num_threads=2))
            else:
                cp=out/f'seed{seed}.pt' if full else old/f'seed{seed}.pt'
                def new():return core.Model(120,c).cuda() if which==620 else core.Model(c).cuda() if which==506 else core.Model(c,mu,sd).cuda()
                def infer(m):return core.predict(m,ox,ou,memory,labels,musers) if which==620 else core.predict(m,ox,om,oi,ow) if which==506 else predict(m,ox,om)
                if full:
                    if which==620:m,_=core.train(z,x,y,users,memory,labels,musers,c,p,seed,False)
                    elif which==506:m=core.fit(x,y,mask,ideal,idx,weight,c,seed,False)
                    else:m=core.fit(x,y,mask,ideal,mu,sd,c,seed,False)
                    torch.save(dict(state_dict={k:t.detach().cpu() for k,t in m.state_dict().items()},config=c,mean=mu,std=sd,knots=knots,seed=seed,epochs=p.get('epochs',c.get('epochs'))),cp)
                else:
                    ck=torch.load(cp,weights_only=False,map_location='cpu');m=new();m.load_state_dict(ck['state_dict'])
                    if 'mean' in ck:np.testing.assert_array_equal(mu,ck['mean']);np.testing.assert_array_equal(sd,ck['std'])
                v=infer(m);r=new();r.load_state_dict(torch.load(cp,weights_only=False,map_location='cpu')['state_dict']);np.testing.assert_array_equal(v,infer(r))
                if which!=620:v=v[om.cpu().numpy()]
            values.append(v);del m,r;gc.collect();torch.cuda.empty_cache();print('HEAD',which,stage,seed,flush=True)
        h=np.full(d.shape,-1e6,np.float64);h[z['outer_users'],z['outer_items']]=np.mean(values,axis=0)
        if not full:np.testing.assert_array_equal(h,np.load(old/'standalone.npz')['scores'])
        np.savez_compressed(out/'head.npz',scores=h);dump(out/'complete.json',dict(status='passed',selected_validation_replay_exact=not full,full_historical_queries=3660 if full else None,checkpoint_exact=True,source_sha256=sha256(__file__),feature_sha256=sha256(path),seconds=time.monotonic()-start))
        del z,values;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--head',type=int,required=True);a=ap.parse_args();setup();run(a.head)
