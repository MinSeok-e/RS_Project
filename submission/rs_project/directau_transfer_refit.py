"""Replay selected validation models, refit the specialist, export two fixed submissions."""
import argparse,json,os,subprocess
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
from .directau_transfer import DirectAU,fit,scores,transfer,uniformity
from .data import load_data,sha256
from .evaluation import topk,ranking_metrics,write_submission
from .personal_rating_refit import source_hashes,arrays
from .io_utils import dump

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert os.getenv('SLURM_JOB_ID');a.out.mkdir(parents=True,exist_ok=False)
    c=json.loads(a.config.read_text());data=load_data('../data')
    assert data.summary()['split_sha256']=='d5aecc2fc6b2c8b991afc65bbdc1c88e63254f51ac9b5d8a0ce68ebc139f23c7'
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    inputs=[a.config,Path(c['validation_base']),Path(c['validation_specialist'])]
    valfit=data.matrix(data.train_rows,dtype=np.float32);active=np.flatnonzero(valfit.any(0));x=torch.as_tensor(valfit[:,active],device='cuda');bag=[]
    for seed in c['seeds']:
        path=Path(c['validation_heads'])/f'directau_{seed}.pt';inputs.append(path);old=torch.load(path,map_location='cpu',weights_only=False)
        assert old['epochs']==c['epochs'];np.testing.assert_array_equal(active,old['active'])
        m=fit(x,seed,c['epochs'])
        for name,param in m.state_dict().items():torch.testing.assert_close(param.cpu(),old['state_dict'][name],atol=1e-6,rtol=1e-5)
        values=scores(m,active,valfit.shape);bag.append(values);torch.save(m.cpu().state_dict(),a.out/f'validation_seed{seed}.pt')
        print('VALIDATION_RETRAIN',seed,'passed',flush=True)
    valau=np.mean(bag,axis=0);refau=arrays(c['validation_specialist']);np.testing.assert_allclose(valau,refau['scores'],atol=1e-6,rtol=1e-5)
    np.testing.assert_array_equal(topk(valau,valfit.astype(bool),valfit.any(0)),refau['rankings'])
    base=arrays(c['validation_base'])['scores'];checks={}
    for spec in c['exports']:
        ref=arrays(spec['validation_predictions']);inputs.append(Path(spec['validation_predictions']))
        # Extracted inference rules must reproduce the originally selected scores exactly.
        result=transfer(base,refau['scores'],valfit,spec['method'],spec['amount']);np.testing.assert_array_equal(result,ref['scores'])
        replay=transfer(base,valau,valfit,spec['method'],spec['amount']);ranks=topk(replay,valfit.astype(bool),valfit.any(0));np.testing.assert_array_equal(ranks,ref['rankings'])
        metric=ranking_metrics(ranks,data.targets())[0]['ndcg@20'];assert abs(metric-spec['validation_ndcg20'])<1e-12
        checks[spec['version']]=dict(status='passed',ndcg20=metric,extracted_scores_exact=True,retrained_ranks_exact=True)
    parent_path=Path(c['base_manifest']);parent=json.loads(parent_path.read_text())
    assert parent['data_hashes']==data.hashes and parent['fit_interactions']==len(data.users)
    full=data.matrix(np.arange(len(data.users)),dtype=np.float32);fullseen=full.astype(bool);fullactive=full.any(0)
    basepath=Path(parent['root_scores']);assert sha256(basepath)==parent['root_scores_sha256'];fullbase=np.load(basepath);inputs.extend([parent_path,basepath])
    parentcsv=a.out/'parent_replay.csv';write_submission(parentcsv,data,topk(fullbase,fullseen,fullactive),fullseen)
    assert sha256(parentcsv)==parent['submissions']['hybrid_ensemble']['sha256']
    active=np.flatnonzero(fullactive);x=torch.as_tensor(full[:,active],device='cuda');bag=[];rankers=parent.get('rankers',[]).copy()
    for seed in c['seeds']:
        m=fit(x,seed,c['epochs']);v=scores(m,active,full.shape);path=a.out/f'full_seed{seed}.pt'
        torch.save(dict(state_dict=m.cpu().state_dict(),active=active,seed=seed,epochs=c['epochs'],fit_interactions=len(data.users)),path)
        ck=torch.load(path,map_location='cpu',weights_only=False);replay=DirectAU(len(full),len(active)).cuda();replay.load_state_dict(ck['state_dict'])
        np.testing.assert_array_equal(v,scores(replay,active,full.shape));bag.append(v)
        rankers.append(dict(checkpoint=str(path.resolve()),checkpoint_sha256=sha256(path)))
        print('FULL_REFIT',seed,'passed',flush=True)
    fullau=np.mean(bag,axis=0);np.save(a.out/'specialist_scores.npy',fullau)
    inputs.append(a.out/'specialist_scores.npy');source=Path(__file__).resolve().parents[1]
    stages=[dict(source_root=parent['source_root'],source_sha256=parent['source_sha256'])]+parent.get('stage_sources',[])
    for spec in c['exports']:
        out=a.out/spec['version'];out.mkdir();score=transfer(fullbase,fullau,full,spec['method'],spec['amount']);np.save(out/'scores.npy',score)
        csv=out/'recommendations.csv';valid=write_submission(csv,data,topk(score,fullseen,fullactive),fullseen)
        replay_score=transfer(np.load(basepath),np.load(a.out/'specialist_scores.npy'),full,spec['method'],spec['amount']);np.testing.assert_array_equal(score,replay_score)
        replaycsv=out/'replay.csv';write_submission(replaycsv,data,topk(replay_score,fullseen,fullactive),fullseen);assert sha256(csv)==sha256(replaycsv)
        manifest=dict(run_id=a.out.name+'_'+spec['version'],status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=stages,rankers=rankers,data_hashes=data.hashes,fit_interactions=len(data.users),selected_validation_ndcg20=spec['validation_ndcg20'],validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,selected_export=spec,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str(csv.resolve()),sha256=sha256(csv),parameters=dict(keyword=spec['keyword']),checks=valid)})
        dump(out/'manifest.json',manifest);dump(out/'extraction_audit.json',checks[spec['version']]);dump(out/'input_hashes.json',{str(p.resolve()):sha256(p) for p in inputs})
        dump(out/'full_audit.json',dict(status='passed',fit_interactions=len(data.users),checkpoint_replay_exact=True,csv_replay_exact=True,parent_csv_exact=True,checks=valid,validation_ndcg20=None))
        dump(out/'complete.json',dict(status='complete',manifest=str((out/'manifest.json').resolve())))
    dump(a.out/'complete.json',dict(status='complete',exports=[x['version'] for x in c['exports']]))
    print('COMPLETE',str(a.out),flush=True)
if __name__=='__main__':main()
