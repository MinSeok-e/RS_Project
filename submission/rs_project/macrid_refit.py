"""Refit the selected MacridVAE on full competition training data and export CSV."""
import argparse
from datetime import datetime,timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import socket
from time import perf_counter
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .data import load_data,sha256
from .evaluation import topk,write_submission
from .io_utils import dump
from .macrid import MacridVAE

ARCH_KEYS=('dim','concepts','dropout','temperature','prior_std','gumbel')

@torch.no_grad()
def predict(model,x):
    model.eval()
    return torch.cat([model(x[j:j+128])[0] for j in range(0,len(x),128)]).cpu().numpy()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--config',required=True);p.add_argument('--out',required=True)
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Use a Slurm job with an allocated GPU')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    c=json.loads(Path(args.config).read_text())
    if c['model']!='macrid' or c['epochs']<1:raise ValueError('Invalid MacridVAE config')
    data=load_data(args.data)
    if data.hashes!=c['data_hashes']:raise ValueError('Competition data hashes changed')
    full=data.matrix(np.arange(len(data.users)),dtype=np.float32)
    if int(full.sum())!=c['fit_interactions'] or int(full.sum())!=len(data.users):
        raise ValueError('Full refit must include every training interaction')
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).resolve().parents[1]
    hashes={str(f.relative_to(source)):sha256(f) for folder in ['rs_project','configs','scripts','slurm','tests']
            for f in sorted((source/folder).rglob('*')) if f.is_file() and '__pycache__' not in f.parts}
    manifest={'run_id':out.name,'status':'running','smoke':False,'utc':datetime.now(timezone.utc).isoformat(),
              'quota_utc_date':str(datetime.now(timezone.utc).date()),'job_id':os.environ['SLURM_JOB_ID'],
              'hostname':socket.gethostname(),'source_commit':os.environ['RS_SOURCE_COMMIT'],
              'source_commit_role':'repository base before submission commit; source_sha256 identifies executed files',
              'source_root':str(source),'source_sha256':hashes,'data_hashes':data.hashes,
              'fit_interactions':len(data.users),'users':data.shape[0],'items':data.shape[1],
              'test_users':len(data.test_ids),'config':c,'submissions':{},'validation_ndcg20':None,
              'selection_validation_ndcg20':c['selection_validation_ndcg20'],
              'versions':{k:importlib.metadata.version(k) for k in ['numpy','scipy','torch','threadpoolctl']}}
    dump(out/'manifest.json',manifest)
    torch.manual_seed(c['seed']);torch.cuda.manual_seed_all(c['seed']);rng=np.random.default_rng(c['seed'])
    x=torch.as_tensor(full,device='cuda')
    model=MacridVAE(data.shape[1],**{k:c[k] for k in ARCH_KEYS}).cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=c['lr'])
    updates=0;history=[];start=perf_counter()
    with threadpool_limits(limits=2):
        for epoch in range(1,c['epochs']+1):
            model.train();order=rng.permutation(len(x));losses=[]
            for offset in range(0,len(order),c['batch']):
                batch=x[torch.as_tensor(order[offset:offset+c['batch']],device='cuda')]
                logits,kl=model(batch)
                anneal=min(c['beta'],updates/(5*math.ceil(len(x)/c['batch'])))
                loss=(-(logits.log_softmax(-1)*batch).sum(-1)+anneal*kl).mean()+c['reg']*model.l2()
                if not torch.isfinite(loss):raise ValueError('Nonfinite full-refit loss')
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();updates+=1
                losses.append(float(loss.detach()))
            if epoch==1 or epoch%25==0 or epoch==c['epochs']:
                row={'epoch':epoch,'updates':updates,'loss':float(np.mean(losses)),'anneal':anneal}
                history.append(row);dump(out/'training_history.json',history);print(json.dumps(row),flush=True)
        checkpoint=out/'macrid_full.pt'
        torch.save({'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    'config':c,'user_ids':data.user_ids.tolist(),'item_ids':data.item_ids.tolist(),
                    'fit_interactions':len(data.users),'epochs':c['epochs'],'updates':updates},checkpoint)
        scores=predict(model,x);rankings=topk(scores,full,full.any(0))
        restored=torch.load(checkpoint,map_location='cpu',weights_only=True)
        replay=MacridVAE(data.shape[1],**{k:c[k] for k in ARCH_KEYS}).cuda()
        replay.load_state_dict(restored['state_dict'])
        replay_scores=predict(replay,x)
        np.testing.assert_allclose(scores,replay_scores,atol=1e-6,rtol=1e-6)
        np.testing.assert_array_equal(rankings,topk(replay_scores,full,full.any(0)))
        csv=out/'macrid.csv';checks=write_submission(csv,data,rankings,full)
        predictions=out/'predictions.npz';np.savez_compressed(predictions,scores=scores,rankings=rankings)
    manifest.update(status='complete',checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
                    predictions=str(predictions),predictions_sha256=sha256(predictions),
                    checkpoint_rankings_verified=True,fit_seconds=perf_counter()-start,
                    peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    manifest['submissions']['macrid']={'path':str(csv),'sha256':sha256(csv),'parameters':c,'checks':checks}
    dump(out/'manifest.json',manifest)
    print(json.dumps({'manifest':str(out/'manifest.json'),'checks':checks,'seconds':manifest['fit_seconds']}),flush=True)

if __name__=='__main__':main()
