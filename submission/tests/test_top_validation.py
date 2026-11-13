"""Replay all selected full-data checkpoints and independently reconstruct the CSVs."""
import argparse, gc, json, os
from pathlib import Path
import numpy as np
import torch
from rs_project.data import load_data, sha256
from rs_project.personal_rating_refit import source_hashes
from rs_project.submission_bases import full_context
from rs_project.mapped_linear import MappedLinear
from rs_project.top_validation_models import SUPERVISION, head_prediction
from rs_project.rare_candidate import Student, to_device, infer, dense
from rs_project.ensemble import transform
from rs_project.evaluation import write_submission


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=a.out;complete=json.loads((out/'complete.json').read_text());assert complete['status']=='complete'
    manifests=[json.loads(Path(x).read_text()) for x in complete['manifests']];c=manifests[0]['config']
    for path,h in json.loads((out/'input_hashes.json').read_text()).items():assert sha256(path)==h
    for m in manifests:
        assert source_hashes(Path(m['source_root']))==m['source_sha256']
        for r in m['rankers']:assert sha256(r['checkpoint'])==r['checkpoint_sha256']
    data=load_data('../data');ctx=full_context(data);eligible=~ctx.seen&ctx.active[None]
    q=torch.load(out/'full/head_inputs.pt',map_location='cpu',weights_only=False)
    for key in ['outer','outer_mask','outer_context']:q[key]=q[key].cuda()
    assert len(q['users'])==3660 and len(data.users)==80621
    scores={};artifacts=[]
    for kind in SUPERVISION+['macro_consistency']:
        bag=[]
        for path in sorted((out/'full'/kind).glob('seed*.pt')):
            ck=torch.load(path,map_location='cpu',weights_only=False)
            model=MappedLinear(data.shape[0],'quadratic').cuda();model.load_state_dict(ck['state_dict']);model.eval();bag.append(head_prediction(model,q))
        assert len(bag)==(6 if kind=='temporal_jackknife' else 4)
        head=np.mean(bag,0);np.testing.assert_array_equal(head,np.load(out/'full'/kind/'head.npy'))
        scores[kind]=.6*q['base']+.4*transform(head,eligible,'rrf')
        del bag,model
    scores['supervision_consensus']=.5*np.load(Path(c['rare_parent_full'])/'scores.npy')+.5*np.mean([scores[k] for k in SUPERVISION],axis=0)
    del q,head;gc.collect();torch.cuda.empty_cache()
    for kind in ['neighbor_tail_expansion','graph_tail_expansion']:
        q=to_device(torch.load(out/'full'/(kind+'_inputs.pt'),map_location='cpu',weights_only=False));bag=[]
        for path in sorted((out/'full'/kind).glob('seed*.pt')):
            model=Student(data.shape[0],q['init']);model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True));pred=infer(model,q['outer'])
            old=q['outer']['old'].cpu().numpy();np.testing.assert_array_equal(pred[old],q['outer']['teacher'].cpu().numpy()[old]);bag.append(pred)
        head=dense(np.mean(bag,0),q['outer'],data.shape);np.testing.assert_array_equal(head,np.load(out/'full'/kind/'head.npy'))
        scores[kind]=.6*q['base']+.4*transform(head,eligible,'rrf');del q,bag,model,head;gc.collect();torch.cuda.empty_cache()
    reports=[]
    for m in manifests:
        e=m['selected_export'];folder=out/e['version'];score=scores[e['method']]
        assert m['data_hashes']==data.hashes and m['validation_ndcg20'] is None
        np.testing.assert_array_equal(score,np.load(folder/'scores.npy'))
        ranks=np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20]
        checks=write_submission(folder/'independent_replay.csv',data,ranks,ctx.seen)
        assert sha256(folder/'independent_replay.csv')==sha256(folder/'recommendations.csv')
        artifacts.extend([folder/'scores.npy',folder/'recommendations.csv',folder/'manifest.json'])
        reports.append(dict(version=e['version'],checkpoint_scores_exact=True,fullsort_csv_exact=True,checks=checks))
    report=dict(status='passed',models=reports,artifacts={str(p.resolve()):sha256(p) for p in artifacts},verifier_sha256=sha256(__file__),gpu=torch.cuda.get_device_name())
    (out/'independent_replay_audit.json').write_text(json.dumps(report,indent=2)+'\n');print('INDEPENDENT_REPLAY',json.dumps(reports),flush=True)

if __name__=='__main__':main()
