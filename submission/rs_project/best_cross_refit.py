"""Refit the three fixed v96 heads and export the fixed v93 -> DCN -> CIN -> DCN chain.
Run only on Slurm; full fits use all competition interactions, never old-holdout evaluation.
"""
import argparse,gc,json,os,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from .data import load_data,sha256
from .evaluation import topk,ranking_metrics,write_submission
from .confirmed_median_refit import arrays,setup
from . import confirmed_neural as neural
from .best_cross_models import model
from .top3_dec4_export import mix
ROOT=Path('report/submit96_best_local')
OUT=Path('results/best_cross_20261204_v96')
PARENT=Path('results/confirmed_median_20261204_v93')
CONFIG=Path('submission/configs/v96.json')

def dump(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def settings():
    p=json.loads(CONFIG.read_text());assert p['version']==96
    for path,h in json.loads((ROOT/'sources.json').read_text()).items():assert sha256(path)==h,path
    return p

def fit(index):
    start=time.monotonic();p=settings();spec=p['heads'][index];assert torch.cuda.get_device_name()==spec['gpu']
    ref=Path(spec['reference']);oldr=json.loads((ref/'results.json').read_text());c=oldr['method'];assert oldr['status']=='passed' and oldr['checkpoint_exact'] and oldr['selected_epoch']==spec['epochs']
    for f,h in {**oldr['execution_sources'],**oldr['feature_sha256'],**oldr['checkpoint_sha256']}.items():assert sha256(f)==h
    folder=ROOT/spec['name'];folder.mkdir(exist_ok=False);records={};original_prepare=neural.prepare;neural.Model=model
    for stage in ['validation','full']:
        d,z,raw,query,rows,w,support,cw,featurehash=arrays(stage,True);assert raw.shape[1]==query.shape[1]==166
        if stage=='validation':assert len(rows)==728701
        pp=original_prepare(raw[support]);neural.prepare=lambda x:pp
        trainraw=np.ascontiguousarray(raw[rows]);del raw;gc.collect();vx=torch.from_numpy(neural.transform(pp,query)).cuda();values=[];paths={};timings=[]
        for j,seed in enumerate(p['seeds']):
            m,prep,record=neural.train(trainraw,z['y'][rows],w,c,seed,spec['epochs']);v=neural.predict(m,vx)
            if stage=='validation':
                old=torch.load(ref/f'seed{seed}.pt',map_location='cpu',weights_only=False)
                assert set(m.state_dict())==set(old['state_dict'])
                for k,value in m.state_dict().items():np.testing.assert_array_equal(value.detach().cpu().numpy(),old['state_dict'][k].numpy(),err_msg=f'{spec["name"]}:{seed}:{k}')
                for k,value in prep.items():np.testing.assert_array_equal(value,old['preprocessor'][k])
                expected=np.load(ref/'seed_predictions.npz')['scores'][j];np.testing.assert_array_equal(v,expected);del old,expected
            path=folder/f'{stage}_seed{seed}.pt';torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},preprocessor=prep,config=c,seed=seed,epochs=spec['epochs'],inputs=featurehash),path);del m;gc.collect();torch.cuda.empty_cache()
            saved=torch.load(path,map_location='cpu',weights_only=False);replay=model(saved['config'],len(saved['preprocessor']['keep'])).cuda();replay.load_state_dict(saved['state_dict']);np.testing.assert_array_equal(v,neural.predict(replay,torch.from_numpy(neural.transform(saved['preprocessor'],query)).cuda()));del replay,saved;gc.collect();torch.cuda.empty_cache()
            values.append(v);paths[str(path)]=sha256(path);timings.append(record);print('VERIFIED_HEAD',spec['name'],stage,seed,time.monotonic()-start,flush=True)
        np.savez_compressed(folder/(stage+'.npz'),scores=np.mean(values,axis=0),seed_scores=np.stack(values),users=z['outer_users'],items=z['outer_items'])
        records[stage]=dict(checkpoint_sha256=paths,predictions_sha256=sha256(folder/(stage+'.npz')),rows=len(rows),features=featurehash,checkpoint_exact=True,timings=timings)
        del trainraw,query,z,d,vx,values;gc.collect();torch.cuda.empty_cache()
    neural.prepare=original_prepare
    dump(folder/'complete.json',dict(status='passed',all3_validation_weights_and_predictions_exact=True,all6_checkpoint_prediction_replays_exact=True,method=c,epochs=spec['epochs'],gpu=torch.cuda.get_device_name(),records=records,source_sha256=sha256(__file__),config_sha256=sha256(CONFIG),seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated()))

def export():
    start=time.monotonic();p=settings();d=load_data('../data');assert d.summary()['split_sha256']=='d5aecc2fc6b2c8b991afc65bbdc1c88e63254f51ac9b5d8a0ce68ebc139f23c7'
    assert sha256(p['local_reference'])==p['local_sha256'];parent=json.loads((PARENT/'manifest.json').read_text());assert parent['fit_interactions']==80621 and parent['historical_queries']==3660
    # Validate parent source, model and data integrity with the same upload verifier.
    import importlib.util
    spec=importlib.util.spec_from_file_location('upload_verifier','submission/scripts/kaggle_project.py');verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier);verifier.verify_manifest(parent,Path('../data'))
    OUT.mkdir(exist_ok=False);heads={};ck={};inputs={}
    for h in p['heads']:
        folder=ROOT/h['name'];r=json.loads((folder/'complete.json').read_text());assert r['status']=='passed' and r['all3_validation_weights_and_predictions_exact'] and r['all6_checkpoint_prediction_replays_exact'];assert r['source_sha256']==sha256(__file__) and r['config_sha256']==sha256(CONFIG)
        for stage,rec in r['records'].items():
            for f,v in rec['checkpoint_sha256'].items():assert sha256(f)==v;ck[f]=v
            f=folder/(stage+'.npz');assert sha256(f)==rec['predictions_sha256'];inputs[str(f)]=sha256(f)
        heads[h['name']]=r
    for stage in ['validation','full']:
        full=stage=='full';path=PARENT/('scores.npy' if full else 'validation.npz');pa=json.loads((PARENT/'independent_replay_audit.json').read_text());assert sha256(path)==pa['artifacts'][str(path.resolve())];saved=np.load(path);s=saved if full else saved['scores'];seen=d.matrix(np.arange(len(d.users)) if full else d.train_rows,dtype=bool)
        if not full:np.testing.assert_array_equal(s,np.load('report/round979/predictions.npz')['scores'])
        for h in p['heads']:
            data=np.load(ROOT/h['name']/(stage+'.npz'));us,it=data['users'],data['items'];np.testing.assert_array_equal(data['scores'],data['seed_scores'].mean(0));assert not seen[us,it].any() and seen.any(0)[it].all()
            s=mix(s,data['scores'].astype(np.float64),us,it,h['alpha'])
            if not full:np.testing.assert_array_equal(s,np.load(h['local_chain'])['scores'])
        rank=topk(s,seen,seen.any(0));eligible=~seen&seen.any(0)[None];np.testing.assert_array_equal(rank,np.argsort(-np.where(eligible,s,-np.inf),axis=1,kind='stable')[:,:20])
        if not full:
            expected=np.load(p['local_reference']);np.testing.assert_array_equal(rank,expected['rankings']);met,per=ranking_metrics(rank,d.targets());per=np.asarray([x['ndcg'] for x in per]);np.testing.assert_allclose(per,expected['ndcg'],rtol=0,atol=1e-14);assert abs(met['ndcg@20']-p['selected_validation_ndcg20'])<1e-14
            np.savez_compressed(OUT/'validation.npz',scores=s,rankings=rank,ndcg=per);dump(OUT/'extraction_audit.json',dict(status='passed',ndcg20=met['ndcg@20'],all3_chain_stages_exact=True,all9_validation_weights_and_predictions_exact=True,independent_fullsort_dcg=True))
        else:
            np.save(OUT/'scores.npy',s);check=write_submission(OUT/'recommendations.csv',d,rank,seen);write_submission(OUT/'replay.csv',d,topk(np.load(OUT/'scores.npy'),seen,seen.any(0)),seen);assert sha256(OUT/'recommendations.csv')==sha256(OUT/'replay.csv')
            dump(OUT/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,all9_new_full_checkpoints_replayed=True,csv=check,no_old_holdout_evaluation_of_full_fits=True,explicit_single_submission_request=True,additional_seed_confirmation_passed=False))
        print('EXPORTED',stage,flush=True);del s,saved;gc.collect()
    sources=json.loads((ROOT/'sources.json').read_text());root=str(Path.cwd().resolve());rankers=parent['rankers']+[dict(checkpoint=str(Path(f).resolve()),checkpoint_sha256=h) for f,h in ck.items()]
    manifest=dict(run_id=OUT.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=root,source_sha256=sources,stage_sources=[dict(source_root=parent['source_root'],source_sha256=parent['source_sha256']),*parent['stage_sources']],rankers=rankers,data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=p['selected_validation_ndcg20'],validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=p,root_scores=str((OUT/'scores.npy').resolve()),root_scores_sha256=sha256(OUT/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((OUT/'recommendations.csv').resolve()),sha256=sha256(OUT/'recommendations.csv'),parameters={'keyword':p['keyword']},checks=check)})
    dump(OUT/'manifest.json',manifest);verifier.verify_manifest(manifest,Path('../data'))
    dump(OUT/'independent_replay_audit.json',dict(status='passed',all18_new_checkpoint_replays_passed=True,local_chain_exact=True,full_csv_exact=True,public_used=False,publication_sources_executed_directly=True,source_sha256=sources,inputs=inputs,artifacts={str(f.resolve()):sha256(f) for f in [OUT/'scores.npy',OUT/'validation.npz',OUT/'recommendations.csv']}));print('READY_V96',p['selected_validation_ndcg20'],time.monotonic()-start,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['fit','export']);ap.add_argument('--index',type=int);args=ap.parse_args();assert os.getenv('SLURM_JOB_ID')
    if args.action=='fit':setup();fit(args.index)
    else:export()
