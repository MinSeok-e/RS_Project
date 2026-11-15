"""Replay the selected checkpoints and reconstruct every full-data submission."""
import argparse,gc,json,os
from pathlib import Path
import numpy as np
import torch
from rs_project.data import load_data,sha256
from rs_project.personal_rating_refit import source_hashes
from rs_project.submission_bases import full_context
from rs_project.mapped_linear import MappedLinear
from rs_project.segmented_refit import archived_components
from rs_project.segmented_models import SegmentedHead,head_predict,rare_predict
from rs_project.rare_candidate import Student,to_device,dense
from rs_project.ensemble import transform
from rs_project.evaluation import write_submission


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out
    assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    complete=json.loads((out/'complete.json').read_text());assert complete['status']=='complete'
    manifests=[json.loads(Path(x).read_text()) for x in complete['manifests']];c=manifests[0]['config']
    for path,h in json.loads((out/'input_hashes.json').read_text()).items():assert sha256(path)==h,path
    for m in manifests:
        assert source_hashes(Path(m['source_root']))==m['source_sha256']
        for r in m['rankers']:assert sha256(r['checkpoint'])==r['checkpoint_sha256']
    data=load_data('../data');ctx=full_context(data);eligible=~ctx.seen&ctx.active[None]
    q=torch.load(out/'full/head_inputs.pt',map_location='cpu',weights_only=False)
    for k,v in q.items():
        if isinstance(v,torch.Tensor):q[k]=v.cuda()
    assert len(q['users'])==3660 and len(data.users)==80621
    teacher=torch.zeros_like(q['truth']);counts=torch.zeros(len(teacher),device='cuda',dtype=torch.int64)
    for fold in range(6):
        held=q['fold_index']==fold;bag=[]
        for seed in c['fit']['seeds']:
            ck=torch.load(out/'full/oof_teachers'/f'fold{fold}_seed{seed}.pt',map_location='cuda',weights_only=False);assert ck['fold']==fold and ck['seed']==seed
            model=MappedLinear(data.shape[0],'quadratic').cuda();model.load_state_dict(ck['state'])
            with torch.no_grad():bag.append(model(q['train'][held],q['mask'][held],q['users'][held],q['context'][held]))
        teacher[held]=torch.stack(bag).mean(0);counts[held]+=1
    assert (counts==1).all();mask=q['mask'];teacher=teacher-(teacher*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True)
    torch.testing.assert_close(teacher,q['oof_teacher'],atol=0,rtol=0);del teacher,bag,model
    fixed,scores=archived_components(data,c,q,True);artifacts=[]
    for kind in c['selected_heads']:
        bag=[]
        for seed in c['fit']['seeds']:
            ck=torch.load(out/'full'/kind/f'seed{seed}.pt',map_location='cuda',weights_only=False);model=SegmentedHead(data.shape[0],kind).cuda();model.load_state_dict(ck['state']);bag.append(head_predict(model,q))
        head=np.mean(bag,0);np.testing.assert_array_equal(head,np.load(out/'full'/kind/'head.npy'))
        scores[kind]=.5*(.6*q['base']+.4*transform(head,eligible,'rrf'))+.5*fixed
    del q,head,model,bag,fixed;gc.collect();torch.cuda.empty_cache()
    q=to_device(torch.load(out/'full/rare_inputs.pt',map_location='cpu',weights_only=False))
    for kind in ['union_rare_weight','union_boundary_ranking']:
        bag=[]
        for seed in c['fit']['seeds']:
            model=Student(data.shape[0],q['init']);model.load_state_dict(torch.load(out/'full'/kind/f'seed{seed}.pt',map_location='cuda',weights_only=False)['state']);pred=rare_predict(model,q['outer'])
            old=q['outer']['old'];pop=q['outer']['pop'];fixed=old&~((pop>=1)&(pop<=5));np.testing.assert_array_equal(pred[fixed.cpu()],q['outer']['teacher'][fixed].cpu());bag.append(pred)
        head=dense(np.mean(bag,0),q['outer'],data.shape);np.testing.assert_array_equal(head,np.load(out/'full'/kind/'head.npy'));scores[kind]=.6*q['base']+.4*transform(head,eligible,'rrf')
    del q,head,model,bag;gc.collect();torch.cuda.empty_cache();reports=[];csvhashes=[]
    for m in manifests:
        e=m['selected_export'];folder=out/e['version'];score=scores[e['method']]
        assert m['data_hashes']==data.hashes and m['validation_ndcg20'] is None
        np.testing.assert_array_equal(score,np.load(folder/'scores.npy'))
        ranks=np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20]
        checks=write_submission(folder/'independent_replay.csv',data,ranks,ctx.seen)
        h=sha256(folder/'recommendations.csv');assert sha256(folder/'independent_replay.csv')==h;csvhashes.append(h)
        artifacts.extend([folder/'scores.npy',folder/'recommendations.csv',folder/'manifest.json'])
        reports.append(dict(version=e['version'],checkpoint_scores_exact=True,fullsort_csv_exact=True,checks=checks))
    assert len(set(csvhashes))==10
    artifacts+=list((out/'full').glob('*/*.pt'))+list((out/'full').glob('*.pt'))+list((out/'full').glob('*/head.npy'))
    report=dict(status='passed',models=reports,unique_csv_count=10,oof_teacher_replay_exact=True,artifacts={str(p.resolve()):sha256(p) for p in artifacts},verifier_sha256=sha256(__file__),gpu=torch.cuda.get_device_name())
    (out/'independent_replay_audit.json').write_text(json.dumps(report,indent=2)+'\n');print('INDEPENDENT_REPLAY',json.dumps(reports),flush=True)

if __name__=='__main__':main()
