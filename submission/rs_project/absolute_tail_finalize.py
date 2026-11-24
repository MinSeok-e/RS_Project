"""Resume only audited export bookkeeping after a completed fit hits its wall time."""
import argparse,csv,gc,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from .absolute_tail import Student,to_device,infer,dense,compose
from .absolute_tail_refit import independent_student
from .data import load_data,sha256
from .io_utils import dump
from .evaluation import topk
from .personal_rating_refit import source_hashes


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--fit-source',type=Path,required=True);a=ap.parse_args();assert os.getenv('SLURM_JOB_ID')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;assert 'TITAN' in torch.cuda.get_device_name().upper()
    out=a.out;assert not (out/'manifest.json').exists();config=a.fit_source/'configs/v73_fit.json';c=json.loads(config.read_text());data=load_data('../data');prior=Path(c['parent_reference_full']);pm=json.loads((prior/'manifest.json').read_text());pa=json.loads((prior/'independent_replay_audit.json').read_text());assert pa['status']=='passed' and pm['data_hashes']==data.hashes
    sealed={**json.loads((prior/'input_hashes.json').read_text()),**pa['artifacts']};sources=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256']),*pm['stage_sources']]
    for source in sources:sealed.update({str(Path(source['source_root'])/k):v for k,v in source['source_sha256'].items()})
    for r in pm['rankers']:sealed[r['checkpoint']]=r['checkpoint_sha256']
    selection=json.loads(Path(c['selection_audit']).read_text());assert selection['status']=='passed'
    sealed.update({str(Path(p).resolve()):h for p,h in selection['artifacts'].items()})
    for p,h in sealed.items():assert sha256(p)==h,p
    inputs=[config,prior/'manifest.json',prior/'scores.npy',Path(c['reference']),Path(c['reference_parent']),Path(c['selection_audit']),Path('report/round48/preparation_audit.json'),Path('report/round278/prepared.pt'),Path('report/round44/prepared.pt'),Path(c['prepared_parent'])/'full/head_inputs.pt',Path(c['historical_features'])/'features.json',Path(c['full_feature_cache'])/'full_features.npz']
    for folder,pattern in [(c['historical_features'],'*.npz'),('report/round278','*_rows.npz'),('report/round278','*_scores.npz'),('report/round48','*_signals.npz')]:inputs+=list(Path(folder).glob(pattern))
    rankers=list(pm['rankers']);checks=[]
    for full in [False,True]:
        stage=out/('full' if full else 'validation');audit=json.loads((stage/'preparation_audit.json').read_text());assert audit['status']=='passed' and sha256(stage/'prepared.pt')==audit['prepared_sha256'];q=to_device(torch.load(stage/'prepared.pt',map_location='cpu',weights_only=False));b=q['outer'];bag=[];base=[]
        for i,seed in enumerate(c['seeds']):
            for proof in audit['teacher_proofs'][i]:
                p=(Path(c['prepared_parent'])/'full/oof_teachers' if full else Path('report/round54/teachers'))/f"fold{proof['fold']}_seed{seed}.pt";assert sha256(p)==proof['checkpoint_sha256'];inputs.append(p)
            inputs.append(Path(c['parent_full'])/'full_heads'/f'seed{seed}.pt' if full else Path('report/round63/control')/f'seed{seed}.pt')
            path=stage/f'seed{seed}.pt';ck=torch.load(path,map_location='cuda',weights_only=True);assert ck['seed']==seed;m=Student(610,q['init'][i]);m.load_state_dict(ck['state']);independent_student(m,b);bag.append(infer(m,b,i));base.append(b['teachers'][i].cpu().numpy());rankers.append(dict(checkpoint=str(path.resolve()),checkpoint_sha256=sha256(path)))
            if not full:
                original=torch.load(Path(c['reference']).parent/f'seed{seed}.pt',map_location='cuda',weights_only=True)['state']
                for k,v in ck['state'].items():torch.testing.assert_close(v,original[k],atol=0,rtol=0)
            del m,ck;gc.collect();torch.cuda.empty_cache()
        head=dense(np.mean(bag,0),b,b['pool'],data.shape);basehead=dense(np.mean(base,0),b,b['old'],data.shape);seen=data.matrix(np.arange(len(data.users)) if full else data.train_rows,dtype=bool);eligible=~seen&seen.any(0)[None];reference=np.load(prior/'scores.npy') if full else np.load(c['reference_parent'])['scores'];score=compose(head,basehead,reference,eligible);ranks=topk(score,seen,seen.any(0));np.testing.assert_array_equal(ranks,np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20])
        for path in [stage/'predictions.npz']+([] if full else [Path(c['reference'])]):
            with np.load(path) as z:
                for k,v in [('head',head),('basehead',basehead),('scores',score),('rankings',ranks)]:np.testing.assert_array_equal(v,z[k])
        if full:
            np.testing.assert_array_equal(score,np.load(out/'scores.npy'))
            with (out/'recommendations.csv').open() as f:rows=list(csv.DictReader(f))
            assert len(rows)==588
            for row,u,ident in zip(rows,data.test_users,data.test_ids):assert int(row['id'])==ident and list(map(int,row['recommendations'].split()))==data.item_ids[ranks[u]].tolist()
        checks.append(dict(stage=stage.name,all4_saved_models_exact=True,independent_student_fullsort=True));print('REPLAY',checks[-1],flush=True);del q,b,bag,base,head,basehead,score,reference;gc.collect();torch.cuda.empty_cache()
    for name in ['extraction_audit.json','full_audit.json']:assert json.loads((out/name).read_text())['status']=='passed'
    metric=json.loads((out/'extraction_audit.json').read_text())['ndcg20'];assert metric==c['selected_validation_ndcg20'];csvcheck=json.loads((out/'full_audit.json').read_text())['csv']
    sealed.update({str(p.resolve()):sha256(p) for p in set(inputs)});dump(out/'input_hashes.json',sealed)
    own=Path(__file__).resolve().parents[1];sources.append(dict(source_root=str(own),source_sha256={'rs_project/absolute_tail_finalize.py':sha256(__file__)}))
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(a.fit_source),source_sha256=source_hashes(a.fit_source),stage_sources=sources,rankers=rankers,data_hashes=data.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=metric,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvcheck)})
    dump(out/'manifest.json',manifest);artifacts={str(p.resolve()):sha256(p) for p in out.rglob('*') if p.is_file()};dump(out/'independent_replay_audit.json',dict(status='passed',artifacts=artifacts,checks=checks,original_fit_job=122650,fit_finished_before_wall_timeout=True,no_fullfit_holdout_evaluation=True));dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID'],recovered_export_only=True));print('COMPLETE',out,flush=True)


if __name__=='__main__':main()
