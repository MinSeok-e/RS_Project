"""Join the selected user-heldout foundation signals after full-data fitting."""
import json,os,time
from pathlib import Path
import numpy as np
from .data import sha256
from .top3_probability_features import transform
ROOT=Path('report/submit_top3_20261203')
def main():
    assert os.getenv('SLURM_JOB_ID');z=dict(np.load(ROOT/'full/features120.npz'));extras=[];outerextras=[];proof={}
    for kind in ['pfn','icl']:
        values=np.full(len(z['y']),np.nan,np.float32);count=np.zeros(len(values),int);outer=[]
        for fold in range(5):
            folder=ROOT/'full'/(f'pfn646fold{fold}/full/fold{fold}' if kind=='pfn' else f'icl530fold{fold}');a=json.loads((folder/('results.json' if kind=='pfn' else 'complete.json')).read_text());assert a['status']=='passed' and a['checkpoint_exact'];p=np.load(folder/('predictions.npz' if kind=='pfn' else 'probabilities.npz'));rows=p['held_rows' if kind=='pfn' else 'rows'];v=p['held_probability' if kind=='pfn' else 'probability'];values[rows]=v;count[rows]+=1;ctx=np.load(folder/'context.npz');indices=ctx['indices'];assert not np.intersect1d(z['groups'][indices]%610,z['groups'][rows]%610).size;proof[str(folder)]=a
            if kind=='pfn':outer.append(p['outer_probability'])
        assert (count==1).all() and np.isfinite(values).all();ov=np.mean(outer,0) if kind=='pfn' else np.load(ROOT/'full/icl514/probabilities.npz')['probability'];extras.append(transform(values,z['groups']));outerextras.append(transform(ov,z['outer_users']))
    z['x']=np.column_stack([z['x'],*extras]);z['outer_x']=np.column_stack([z['outer_x'],*outerextras]);assert z['x'].shape[1]==132;np.savez_compressed(ROOT/'full/features132.npz',**z);(ROOT/'full/features132_audit.json').write_text(json.dumps(dict(status='passed',sha256=sha256(ROOT/'full/features132.npz'),source_sha256=sha256(__file__),held_users_excluded=True,proof=proof),indent=2)+'\n');print('FEATURES132_READY',flush=True)
if __name__=='__main__':main()
