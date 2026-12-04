"""Resume only missing v96 work after a terminal Slurm timeout.
Keep the original fitting implementation immutable and preserve completed files.
"""
import argparse,json,os,time
from pathlib import Path
import numpy as np
import torch
from . import best_cross_refit as run
from . import confirmed_neural as neural
from .best_cross_models import model
from .data import sha256

def equal(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:equal(a[k],b[k])
    elif isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    else:assert a==b

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--index',type=int,required=True);ap.add_argument('--terminal-proof',required=True);args=ap.parse_args();assert os.getenv('SLURM_JOB_ID')
    proof=Path(args.terminal_proof).read_text();assert '|TIMEOUT|' in proof and '|RUNNING|' not in proof,proof
    p=json.loads(run.CONFIG.read_text());spec=p['heads'][args.index];folder=run.ROOT/spec['name'];assert folder.is_dir() and not (folder/'complete.json').exists()
    source=str(Path(__file__).resolve().relative_to(Path.cwd().resolve()));sp=run.ROOT/'sources.json';sources=json.loads(sp.read_text());sources[source]=sha256(source);sp.write_text(json.dumps(sources,indent=2)+'\n')
    run.setup();real_train=neural.train;real_mkdir=Path.mkdir;real_save=torch.save;real_npz=np.savez_compressed;calls=[]
    def cached_train(raw,y,w,c,seed,epochs,*extra,**kwargs):
        stage='validation' if len(calls)<3 else 'full';path=folder/f'{stage}_seed{seed}.pt';assert seed==p['seeds'][len(calls)%3];assert len(raw)==728701 if stage=='validation' else len(raw)>728701
        if path.exists():
            ck=torch.load(path,map_location='cpu',weights_only=False);assert ck['seed']==seed and ck['epochs']==epochs and ck['config']==c;pp=neural.prepare(raw);equal(pp,ck['preprocessor']);m=model(c,len(pp['keep'])).cuda();m.load_state_dict(ck['state_dict']);record=dict(selected_epoch=epochs,history=[],rows=len(raw),recovered_without_retraining=True,checkpoint_sha256=sha256(path));result=(m,pp,record)
        else:result=real_train(raw,y,w,c,seed,epochs,*extra,**kwargs)
        calls.append(dict(stage=stage,seed=seed,reused_checkpoint=path.exists()));print('RESUME_HEAD',spec['name'],calls[-1],flush=True);return result
    def mkdir(path,*args,**kwargs):
        if path==folder and path.is_dir():return None
        return real_mkdir(path,*args,**kwargs)
    def save(value,path,*args,**kwargs):
        if Path(path).exists():equal(value,torch.load(path,map_location='cpu',weights_only=False));return None
        return real_save(value,path,*args,**kwargs)
    def npz(path,*args,**kwargs):
        if Path(path).exists():
            assert not args
            with np.load(path) as old:
                assert set(old.files)==set(kwargs)
                for k,v in kwargs.items():np.testing.assert_array_equal(v,old[k])
            return None
        return real_npz(path,*args,**kwargs)
    neural.train=cached_train;Path.mkdir=mkdir;torch.save=save;np.savez_compressed=npz
    try:run.fit(args.index)
    finally:neural.train=real_train;Path.mkdir=real_mkdir;torch.save=real_save;np.savez_compressed=real_npz
    assert len(calls)==6;r=json.loads((folder/'complete.json').read_text());r.update(recovery_source=source,recovery_source_sha256=sha256(source),terminal_proof=args.terminal_proof,recovery=calls,existing_checkpoint_and_prediction_bytes_preserved=True);run.dump(folder/'complete.json',r);run.dump(folder/'recovery.json',dict(status='passed',source_sha256=sha256(source),terminal_proof=proof,calls=calls));print('RECOVERY_COMPLETE',spec['name'],flush=True)
if __name__=='__main__':main()
