"""Quadratic contextual ranker with equal total loss weight per sampled user."""
import numpy as np
import torch
from .mapped_linear import MappedLinear
from .context_refit import linear_prediction
from .personal_rating_refit import prepare


def fit_user_balanced(data, flat, full, stats, served, config, out, reference=None):
    out.mkdir()
    q = prepare(flat, full)
    cm, cs = stats.mean(0), stats.std(0).clip(.001)
    cx = torch.as_tensor(np.clip((stats-cm)/cs, -5, 5), device='cuda')
    co = torch.as_tensor(np.clip((served-cm)/cs, -5, 5), device='cuda')
    users = torch.as_tensor(flat['users'], device='cuda')
    valid = q['truth'].sum(1) > 0
    counts = torch.zeros(data.shape[0], device='cuda').scatter_add_(0, users, valid.float())
    bag, checks = [], []
    for seed in config['seeds']:
        torch.manual_seed(seed)
        model = MappedLinear(data.shape[0], 'quadratic').cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
        rng = np.random.default_rng(seed)
        bootstrap = np.bincount(rng.integers(0, data.shape[0], data.shape[0]), minlength=data.shape[0])
        bootstrap = torch.tensor(bootstrap/bootstrap.mean(), dtype=torch.float32, device='cuda')
        weight = bootstrap[users] * valid / counts[users].clamp_min(1)
        total = torch.zeros_like(counts).scatter_add_(0, users, weight)
        torch.testing.assert_close(total, bootstrap*(counts > 0))
        for _ in range(config['epochs']):
            pred = model(q['train'], q['mask'], users, cx)
            per = -(pred.log_softmax(1)*q['truth']).sum(1)/q['truth'].sum(1).clamp_min(1)
            loss = (per*weight).sum()/weight.sum().clamp_min(1) + model.penalty(config)
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'])
            optimizer.step()
        model.eval()
        score = linear_prediction(model, q, co, data.shape, full)
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        check = dict(seed=seed, loss=float(loss.detach()), per_user_weight_verified=True)
        if reference is not None:
            old = torch.load(reference/f'seed{seed}.pt', map_location='cpu', weights_only=True)
            assert all(torch.count_nonzero(v) == 0 for k, v in old.items() if not k.startswith('core.'))
            for k, v in state.items():
                np.testing.assert_allclose(v.numpy(), old['core.'+k].numpy(), atol=1e-6, rtol=1e-5)
            check['reference_max_weight_error'] = max(float((v-old['core.'+k]).abs().max()) for k, v in state.items())
        checkpoint = dict(state_dict=state, mean=q['mean'], std=q['std'], context_mean=cm,
                          context_std=cs, valid_queries_per_user=counts.cpu(), config=config, seed=seed)
        path = out/f'seed{seed}.pt'
        torch.save(checkpoint, path)
        saved = torch.load(path, map_location='cpu', weights_only=False)
        replay = MappedLinear(data.shape[0], 'quadratic').cuda()
        replay.load_state_dict(saved['state_dict'])
        replay.eval()
        np.testing.assert_array_equal(linear_prediction(replay, q, co, data.shape, full), score)
        check['checkpoint_prediction_exact'] = True
        bag.append(score)
        checks.append(check)
        print('USER_BALANCED', check, flush=True)
    return np.mean(bag, axis=0), checks
