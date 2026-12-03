"""Candidate edges and identifier profiles using only each query's history."""
import gc,json,os
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .data import load_data,sha256
from .rerank import context,inner_context
from .top3_identifier import features
from .submission_bases import full_context
from .top3_refit_features import ROOT,BASE,dump

def main():
    assert os.getenv('SLURM_JOB_ID');out=ROOT/'full';out.mkdir(exist_ok=True);z=dict(np.load(BASE/'full/features.npz'));d=load_data('../data');cache=Path('results/linear29_features_89637/features');meta=json.loads((cache/'features.json').read_text());oldg=np.load('report/round505/graphs.npz');full=np.load('results/linear_bootstrap_final_20261107T091321_2839260/full_features.npz');np.testing.assert_array_equal(full['users'],z['outer_users']);np.testing.assert_array_equal(full['items'],z['outer_items']);width=int(np.bincount(z['groups']).max());owidth=int(np.bincount(z['outer_users'],minlength=610).max());gi=np.zeros((3660,width,16),np.int16);gw=np.zeros((3660,width,16),np.float32);raw=[];trainitems=[];shuffled=np.random.default_rng(2020).permutation(d.item_ids)
    with threadpool_limits(limits=2):
        for f,e in enumerate(meta['checks']+[{'fold':'serving'}]):
            serving=e['fold']=='serving';ctx=full_context(d) if serving else context(d,d.train_rows,[]) if e['fold']=='outer' else inner_context(d,e['fraction']);q=full if serving else np.load(cache/(e['fold']+'.npz'));u,i=q['users'],q['items'];g=z['outer_users'] if serving else z['groups'][z['groups']//610==f]%610;np.testing.assert_array_equal(u,g);v=np.concatenate([features(d.item_ids,ctx,u,i),features(shuffled,ctx,u,i)],1)
            if not serving:
                raw.append(v);trainitems.append(i);a=oldg['indices'][f*610:(f+1)*610] if f<5 else oldg['outer_indices'];b=oldg['weights'][f*610:(f+1)*610] if f<5 else oldg['outer_weights'];gi[f*610:(f+1)*610,:a.shape[1]]=a;gw[f*610:(f+1)*610,:b.shape[1]]=b
            else:
                outerraw=v;oi=np.zeros((610,owidth,16),np.int16);ow=np.zeros((610,owidth,16),np.float32);x=ctx.x.astype(np.float32);pop=x.sum(0);co=x.T@x;co/=np.sqrt(pop[:,None]*pop[None,:]).clip(1);support=x.T@x;co*=support/(support+10);del support;np.fill_diagonal(co,-1)
                for user in range(610):
                    ids=i[u==user];sim=co[np.ix_(ids,ids)];order=np.argsort(-sim,axis=1,kind='stable')[:,:16];oi[user,:len(ids)]=order;ow[user,:len(ids)]=np.take_along_axis(sim,order,axis=1).clip(0)
            print('AUX',e['fold'],len(i),flush=True);del ctx;gc.collect()
    v=np.concatenate(raw);mu=v.mean(0);sd=v.std(0).clip(1e-8);np.savez_compressed(out/'identifier24.npz',train=np.clip((v-mu)/sd,-10,10),outer=np.clip((outerraw-mu)/sd,-10,10),mean=mu,std=sd,shuffled_ids=shuffled);np.savez_compressed(out/'graphs.npz',indices=gi,weights=gw,outer_indices=oi,outer_weights=ow);np.save(out/'train_items.npy',np.concatenate(trainitems));dump(out/'aux_complete.json',dict(status='passed',queries=3660,source_sha256=sha256(__file__),prefix_only_graph=True,feature_sha256=sha256(BASE/'full/features.npz'),artifacts={str(p):sha256(p) for p in [out/'identifier24.npz',out/'graphs.npz',out/'train_items.npy']}))
if __name__=='__main__':main()
