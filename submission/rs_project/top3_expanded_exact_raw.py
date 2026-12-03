"""Use archived full-refit raw teacher scores for imputation statistics (not inverse-rounded values)."""
import gc,json,os,sys,time
from pathlib import Path
import numpy as np,torch
from .data import sha256
from .top3_imputation import transform
ROOT=Path('report/submit_top3_20261203')
def main():
    assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);sys.path.insert(0,'/home/minseok/.local/rs-search-lightgbm-4.6.0');import lightgbm as lgb
    z=dict(np.load(ROOT/'full/expanded108.npz'));old=z['x'][:,53]>.5;oo=z['outer_x'][:,53]>.5;previous=z['x'][old].copy();oprev=z['outer_x'][oo].copy();q=torch.load('results/segmented_20261115T072129_1608539/full/head_inputs.pt',weights_only=False,map_location='cpu');mu,sd=np.asarray(q['mean']),np.asarray(q['std']);del q;gc.collect();parent=Path('results/linear_bootstrap_final_20261107T091321_2839260');tr=np.load(parent/'training_features.npz');outer=np.load(parent/'full_features.npz');raw=tr['features'][:,[1,5,9,13]];oraw=outer['features'][:,[1,5,9,13]];np.testing.assert_allclose(previous[:,[61,65,69,73]]*sd[[1,5,9,13]]+mu[[1,5,9,13]],raw,rtol=2e-5,atol=2e-5);np.testing.assert_allclose(oprev[:,[61,65,69,73]]*sd[[1,5,9,13]]+mu[[1,5,9,13]],oraw,rtol=2e-5,atol=2e-5);cols=np.r_[np.arange(53),np.arange(54,61),np.arange(81,108)];test=np.concatenate([z['x'][~old][:,cols],z['outer_x'][~oo][:,cols]]);pred=[]
    for j in range(4):
        m=lgb.Booster(model_file=str(ROOT/f'full/expanded_prepare/teacher{j}.txt'));pred.append(m.predict(test,num_threads=2).astype(np.float32))
    pp=np.stack(pred,1);n=int((~old).sum());before=z['x'][~old,61:81].copy();obefore=z['outer_x'][~oo,61:81].copy();transform(z,'x',z['groups'],pp[:n],mu,sd,raw);transform(z,'outer_x',z['outer_users'],pp[n:],mu,sd,oraw);np.testing.assert_array_equal(z['x'][old],previous);np.testing.assert_array_equal(z['outer_x'][oo],oprev);delta=float(np.max(np.abs(z['x'][~old,61:81]-before)));odelta=float(np.max(np.abs(z['outer_x'][~oo,61:81]-obefore)));np.savez_compressed(ROOT/'full/expanded108_exact.npz',**z);r=dict(status='passed',source_sha256=sha256(__file__),sha256=sha256(ROOT/'full/expanded108_exact.npz'),archived_raw_statistics=True,historical_max_change=delta,outer_max_change=odelta,old_features_exact=True);(ROOT/'full/expanded_exact_audit.json').write_text(json.dumps(r,indent=2)+'\n');print(r,flush=True)
if __name__=='__main__':main()
