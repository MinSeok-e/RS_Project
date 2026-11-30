"""Refit the selected two-loss DeepSets and candidate-attention ensemble."""
import argparse
import gc
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .data import load_data, sha256
from .neural_ranker import QueryRanker, pack
from .linear_future import independent_positive_loss
from .query_tabular import fit_preprocessing
from .evaluation import topk, ranking_metrics, write_submission
from .personal_rating_refit import source_hashes
from .vae_leaf_shrink import audited_parent
from .io_utils import dump


class SelectedModel(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.kind = spec['architecture']
        if self.kind == 'deepset_base':
            self.base = QueryRanker(108, 128, 'deepset')
        elif self.kind == 'deepset_net':
            self.net = QueryRanker(108, 128, 'deepset')
        else:
            assert self.kind == 'selfattention'
            self.phi = nn.Sequential(nn.Linear(108, 64), nn.GELU(), nn.Dropout(.1))
            layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=.1, activation='gelu', batch_first=True, norm_first=True)
            self.transformer = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
            self.rho = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x, mask):
        if self.kind == 'deepset_base': return self.base(x, mask)
        if self.kind == 'deepset_net': return self.net(x, mask)
        h = self.transformer(self.phi(x), src_key_padding_mask=~mask)
        return self.rho(h).squeeze(-1).masked_fill(~mask, -1e4)


def loss_value(scores, labels, mask, ideal, objective):
    if objective == 'independent':
        return independent_positive_loss(scores, labels.bool() & mask, mask)
    positive = (labels > 0) & mask
    valid = positive.any(1)
    if not valid.any(): return scores.sum()*0
    negative = mask & ~positive
    valid &= negative.any(1)
    denominator = torch.logsumexp(scores.masked_fill(~negative, -1e4), dim=1)
    numerator = (F.softplus(denominator[:, None]-scores)*positive).sum(1)
    weights = positive.sum(1)/ideal
    return (numerator[valid]/ideal[valid]).sum()/weights[valid].sum().clamp_min(1e-8)


def fit(x, y, mask, ideal, spec, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SelectedModel(spec).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(np.arange(len(x)))
        for start in range(0, len(order), 16):
            ix = torch.tensor(order[start:start+16], device='cuda')
            loss = loss_value(model(x[ix], mask[ix]), y[ix], mask[ix], ideal[ix], spec['objective'])
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
    return model


def predict(model, x, mask):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i+16], mask[i:i+16]) for i in range(0, len(x), 16)]).cpu().numpy()


def ideal_counts(data, full):
    length = np.bincount(data.users[data.train_rows], minlength=610)
    starts = np.stack([np.maximum(2, np.minimum(length-1, (length*f).astype(int))) for f in [.4, .5, .6, .7, .8]])
    counts = np.minimum(length[None]-starts, np.ceil(starts*.25).astype(int))
    if full:
        counts = np.vstack([counts, np.bincount(data.users, minlength=610)-length])
    disc = np.r_[0, np.cumsum(1/np.log2(np.arange(2, 22)))]
    return torch.tensor(disc[np.minimum(counts.reshape(-1), 20)], dtype=torch.float32, device='cuda')


def load_features(config, stage, parent_inputs):
    folder = Path(config['feature_directory'])/stage
    path = folder/'features.npz'
    audit = json.loads((folder/'feature_audit.json').read_text())
    assert audit['status'] == 'passed'
    assert sha256(path) == audit['sha256'] == parent_inputs[str(path.resolve())]
    z = dict(np.load(path))
    assert len(np.unique(z['groups'])) == (3050 if stage == 'validation' else 3660)
    return z, path


def run_member(config, output, index, data):
    spec = config['members'][index]
    parent, _, _ = audited_parent(config['score_parent'], data)
    parent_inputs = json.loads((parent/'input_hashes.json').read_text())
    checks = []
    for stage in ['validation', 'full']:
        folder = output/stage/spec['name']
        folder.mkdir(parents=True, exist_ok=False)
        z, path = load_features(config, stage, parent_inputs)
        counts = np.bincount(z['groups'])
        outercounts = np.bincount(z['outer_users'], minlength=610)
        mu, sd, knots = fit_preprocessing(z['x'], bins=4)
        x, y, mask = pack(z['x'], z['y'], counts, int(counts.max()), mu, sd)
        ox, _, om = pack(z['outer_x'], None, outercounts, int(outercounts.max()), mu, sd)
        x, ox = x.clamp(-10, 10), ox.clamp(-10, 10)
        ideal = ideal_counts(data, stage == 'full')
        if stage == 'validation':
            original = torch.load('report/round44/prepared.pt', weights_only=False, map_location='cpu')
            torch.testing.assert_close(ideal.cpu(), original['idcg'].float(), rtol=0, atol=0)
            del original
        values = []
        for seed in config['seeds']:
            model = fit(x, y, mask, ideal, spec, seed, config['epochs'])
            value = predict(model, ox, om)
            state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
            checkpoint = folder/f'seed{seed}.pt'
            torch.save(dict(state_dict=state, config=spec, mean=mu, std=sd, knots=knots, epochs=config['epochs'], seed=seed), checkpoint)
            replay = SelectedModel(spec).cuda()
            replay.load_state_dict(torch.load(checkpoint, weights_only=False)['state_dict'])
            np.testing.assert_array_equal(value, predict(replay, ox, om))
            if stage == 'validation':
                old = torch.load(Path(spec['selected_models'])/f'seed{seed}.pt', weights_only=False, map_location='cpu')
                np.testing.assert_array_equal(mu, old['mean'])
                np.testing.assert_array_equal(sd, old['std'])
                assert state.keys() == old['state_dict'].keys()
                for k,v in state.items(): torch.testing.assert_close(v, old['state_dict'][k], rtol=0, atol=0)
            values.append(value[om.cpu().numpy()])
            del model, replay
            gc.collect();torch.cuda.empty_cache()
            print('FIT', stage, spec['name'], seed, flush=True)
        head = np.full(data.shape, -1e6, np.float64)
        head[z['outer_users'], z['outer_items']] = np.mean(values, 0)
        if stage == 'validation':
            np.testing.assert_array_equal(head, np.load(Path(spec['selected_models'])/'standalone.npz')['scores'])
        np.savez_compressed(folder/'head.npz', scores=head)
        checks.append(dict(stage=stage, checkpoint_exact=True, selected_head_exact=stage=='validation', feature_sha256=sha256(path)))
        del z,x,y,mask,ox,om,ideal,head,values
        gc.collect();torch.cuda.empty_cache()
    dump(output/f'{spec["name"]}_complete.json', dict(status='passed', checks=checks, source_sha256=sha256(__file__), job=os.environ['SLURM_JOB_ID']))


def combine(base, heads, users, items, alpha):
    normalized = []
    for scores in heads:
        h = np.zeros(len(users), np.float64)
        for u in range(610):
            mask = users == u
            value = scores[u, items[mask]]
            h[mask] = (value-value.mean())/max(value.std(), 1e-8)
        normalized.append(h)
    head = np.full(base.shape, -1e6, np.float64)
    head[users, items] = np.mean(normalized, axis=0)
    result = base.copy()
    for u in range(610):
        ii = items[users == u]
        assert np.all(np.diff(ii) > 0)
        b,h = base[u,ii],head[u,ii]
        bz,hz = (b-b.mean())/max(b.std(),1e-8),(h-h.mean())/max(h.std(),1e-8)
        order = np.argsort(-((1-alpha)*bz+alpha*hz),kind='stable')
        result[u,ii[order]] = np.sort(b)[::-1]
    return result


def export(config, configpath, output, data):
    parent, pm, pa = audited_parent(config['score_parent'], data)
    inputs = json.loads((parent/'input_hashes.json').read_text())
    recorded_inputs = {str(configpath.resolve()):sha256(configpath)}
    rankers = list(pm['rankers'])
    for spec in config['members']:
        proof = json.loads((output/f'{spec["name"]}_complete.json').read_text())
        assert proof['status']=='passed' and proof['source_sha256']==sha256(__file__)
    for stage in ['validation', 'full']:
        z,path = load_features(config, stage, inputs)
        recorded_inputs[str(path.resolve())] = sha256(path)
        parentpath = parent/'scores.npy' if stage=='full' else parent/'validation/predictions.npz'
        assert sha256(parentpath)==pa['artifacts'][str(parentpath.resolve())]
        recorded_inputs[str(parentpath.resolve())] = sha256(parentpath)
        base = np.load(parentpath) if stage=='full' else np.load(parentpath)['scores']
        heads = [np.load(output/stage/m['name']/'head.npz')['scores'] for m in config['members']]
        score = combine(base, heads, z['outer_users'], z['outer_items'], config['alpha'])
        seen = data.matrix(np.arange(len(data.users)) if stage=='full' else data.train_rows, dtype=bool)
        ranks = topk(score, seen, seen.any(0))
        eligible = ~seen & seen.any(0)[None]
        np.testing.assert_array_equal(ranks,np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20])
        np.savez_compressed(output/stage/'predictions.npz',scores=score,rankings=ranks)
        if stage=='validation':
            expected = np.load(config['reference'])
            np.testing.assert_array_equal(score, expected['scores'])
            np.testing.assert_array_equal(ranks, expected['rankings'])
            metric,per = ranking_metrics(ranks,data.targets())
            assert metric['ndcg@20']==config['reference_ndcg20']
            np.testing.assert_allclose([r['ndcg'] for r in per],expected['ndcg'],rtol=0,atol=1e-14)
            dump(output/'extraction_audit.json',dict(status='passed',ndcg20=metric['ndcg@20'],exact_features_weights_scores_ranks=True,validation_checkpoints=9))
        else:
            np.save(output/'scores.npy',score)
            csvcheck = write_submission(output/'recommendations.csv',data,ranks,seen)
            dump(output/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,full_refit_checkpoints=9,csv=csvcheck,no_old_holdout_evaluation=True))
        for checkpoint in (output/stage).rglob('seed*.pt'):
            rankers.append(dict(checkpoint=str(checkpoint.resolve()),checkpoint_sha256=sha256(checkpoint)))
    source=Path(__file__).resolve().parents[1]
    stages=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256']),*pm['stage_sources']]
    manifest=dict(run_id=output.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=stages,rankers=list({r['checkpoint']:r for r in rankers}.values()),data_hashes=data.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=config['reference_ndcg20'],validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=config,root_scores=str((output/'scores.npy').resolve()),root_scores_sha256=sha256(output/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((output/'recommendations.csv').resolve()),sha256=sha256(output/'recommendations.csv'),parameters=dict(keyword=config['keyword']),checks=csvcheck)})
    dump(output/'manifest.json',manifest)
    dump(output/'input_hashes.json',recorded_inputs)
    dump(output/'independent_replay_audit.json',dict(status='passed',exact_validation_refit=True,no_old_holdout_evaluation=True,artifacts={str(p.resolve()):sha256(p) for p in output.rglob('*') if p.is_file()}))
    dump(output/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']))
    print('COMPLETE',output,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--member',type=int);ap.add_argument('--export',action='store_true')
    args=ap.parse_args();assert os.getenv('SLURM_JOB_ID')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True);torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    config=json.loads(args.config.read_text());data=load_data('../data');args.out.mkdir(parents=True,exist_ok=True)
    if args.export:export(config,args.config,args.out,data)
    else:
        assert args.member is not None
        run_member(config,args.out,args.member,data)
if __name__=='__main__':main()
