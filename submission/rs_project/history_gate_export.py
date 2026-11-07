"""History-length gate between two frozen, audited recommendation ensembles."""
import argparse,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .data import load_data,sha256
from .ensemble import transform
from .evaluation import topk,ranking_metrics,write_submission
from .personal_rating_refit import arrays,source_hashes
from .io_utils import dump

def gated(base,other,seen,active,scale=100):
    eligible=~seen&active[None];weight=scale/(seen.sum(1)+scale)
    return (1-weight[:,None])*transform(base,eligible,'rrf')+weight[:,None]*transform(other,eligible,'rrf')

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert os.getenv('SLURM_JOB_ID');a.out.mkdir(parents=True,exist_ok=False)
    c=json.loads(a.config.read_text());data=load_data('../data')
    assert data.summary()['split_sha256']=='d5aecc2fc6b2c8b991afc65bbdc1c88e63254f51ac9b5d8a0ce68ebc139f23c7'
    inputs=[a.config];stages=[];rankers=[]
    with threadpool_limits(limits=1):
        seen=data.matrix(data.train_rows,dtype=bool);active=seen.any(0)
        left=arrays(c['validation_base'])['scores'];right=arrays(c['validation_other'])['scores']
        score=gated(left,right,seen,active,c['history_scale']);ref=arrays(c['validation_ensemble'])
        np.testing.assert_array_equal(score,ref['scores']);ranks=topk(score,seen,active);np.testing.assert_array_equal(ranks,ref['rankings'])
        metric=ranking_metrics(ranks,data.targets())[0]['ndcg@20']
        assert abs(metric-c['selected_validation_ndcg20'])<1e-12 and metric>=.26678
        dump(a.out/'extraction_audit.json',dict(status='passed',ndcg20=metric,exact_scores=True,exact_top20=True))
        seen=data.matrix(np.arange(len(data.users)),dtype=bool);active=seen.any(0);values=[]
        for key in ['base_manifest','other_manifest']:
            path=Path(c[key]);m=json.loads(path.read_text());assert m['data_hashes']==data.hashes and m['fit_interactions']==len(data.users)
            score_path=Path(m['root_scores']);assert sha256(score_path)==m['root_scores_sha256'];values.append(np.load(score_path))
            parent_csv=a.out/(key+'.csv');write_submission(parent_csv,data,topk(values[-1],seen,active),seen)
            assert sha256(parent_csv)==m['submissions']['hybrid_ensemble']['sha256']
            stages.append(dict(source_root=m['source_root'],source_sha256=m['source_sha256']));stages+=m.get('stage_sources',[]);rankers+=m.get('rankers',[])
            inputs+=[path,score_path]
        score=gated(*values,seen,active,c['history_scale']);np.save(a.out/'scores.npy',score)
        csv=a.out/'recommendations.csv';checks=write_submission(csv,data,topk(score,seen,active),seen)
        source=Path(__file__).resolve().parents[1]
        manifest=dict(run_id=a.out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=stages,rankers=rankers,data_hashes=data.hashes,fit_interactions=len(data.users),selected_validation_ndcg20=metric,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,root_scores=str((a.out/'scores.npy').resolve()),root_scores_sha256=sha256(a.out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str(csv.resolve()),sha256=sha256(csv),parameters=dict(keyword=c['keyword']),checks=checks)})
        dump(a.out/'manifest.json',manifest)
        inputs +=[Path(c[k]) for k in ['validation_base','validation_other','validation_ensemble']]
        dump(a.out/'input_hashes.json',{str(p.resolve()):sha256(p) for p in inputs})
        dump(a.out/'full_audit.json',dict(status='passed',parent_csvs_exact=True,checks=checks,validation_ndcg20=None))
    dump(a.out/'complete.json',dict(status='complete',manifest=str((a.out/'manifest.json').resolve())))
    print('COMPLETE',a.out,flush=True)
if __name__=='__main__':main()
