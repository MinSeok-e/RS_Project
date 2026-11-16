"""Independent saved-checkpoint, prefix-anchor and full CSV replay."""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
from rs_project.data import load_data,sha256
from rs_project.context_kernel_refit import load_inputs
from rs_project.context_kernel import ContextKernel,anchors,predict
from rs_project.personal_rating_refit import source_hashes
from rs_project.segmented_refit import archived_components
from rs_project.submission_bases import full_context
from rs_project.ensemble import transform
from rs_project.evaluation import write_submission


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out;assert os.getenv('SLURM_JOB_ID')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;m=json.loads((out/'manifest.json').read_text());c=m['config'];data=load_data('../data');ctx=full_context(data)
    assert m['data_hashes']==data.hashes and m['validation_ndcg20'] is None;assert source_hashes(Path(m['source_root']))==m['source_sha256']
    for p,h in json.loads((out/'input_hashes.json').read_text()).items():assert sha256(p)==h,p
    for r in m['rankers']:assert sha256(r['checkpoint'])==r['checkpoint_sha256']
    q=load_inputs(c,True);assert len(q['users'])==3660;centers,width=anchors(q['context']);bag=[]
    for seed in c['seeds']:
        ck=torch.load(out/'full'/f'seed{seed}.pt',map_location='cuda',weights_only=False);s=ck['state'];torch.testing.assert_close(s['centers'],centers,atol=0,rtol=0);torch.testing.assert_close(s['width'],width,atol=0,rtol=0)
        model=ContextKernel(data.shape[0],s['centers'],s['width']).cuda();model.load_state_dict(s);bag.append(predict(model,q))
    head=np.mean(bag,0);np.testing.assert_array_equal(head,np.load(out/'full/head.npy'));fixed,_=archived_components(data,c,q,True);eligible=~ctx.seen&ctx.active[None]
    score=.5*(.6*q['base']+.4*transform(head,eligible,'rrf'))+.5*fixed;np.testing.assert_array_equal(score,np.load(out/'scores.npy'))
    ranks=np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20];checks=write_submission(out/'independent_replay.csv',data,ranks,ctx.seen);assert sha256(out/'independent_replay.csv')==sha256(out/'recommendations.csv')
    paths=[out/'manifest.json',out/'scores.npy',out/'recommendations.csv',out/'full/head.npy']+list((out/'full').glob('seed*.pt'))
    report=dict(status='passed',training_prefix_anchors_exact=True,checkpoint_scores_exact=True,fullsort_csv_exact=True,checks=checks,artifacts={str(p.resolve()):sha256(p) for p in paths},source_sha256=sha256(__file__),gpu=torch.cuda.get_device_name())
    (out/'independent_replay_audit.json').write_text(json.dumps(report,indent=2)+'\n');print('INDEPENDENT_REPLAY',json.dumps(checks),flush=True)
if __name__=='__main__':main()
