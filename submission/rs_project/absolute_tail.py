"""Absolute-EASE rare retrieval with a distilled, contextual linear tail head."""
import numpy as np
import torch
from torch.nn import functional as F
from .rare_candidate import Student, phi
from .ensemble import transform


@torch.no_grad()
def evidence(ctx):
    active = np.flatnonzero(ctx.active)
    x = torch.tensor(ctx.x[:, active], device='cuda', dtype=torch.float64)
    reg = 300.
    k = torch.linalg.inv(x @ x.T + reg * torch.eye(len(x), device=x.device, dtype=x.dtype))
    f = k @ x
    diag = (1 - (x * f).sum(0)) / reg
    assert (diag > 0).all()
    b = x.T @ (f / (reg * diag)[None])
    b.diagonal().sub_(1 / (reg * diag) - 1)
    b = torch.round(b, decimals=12)
    b.diagonal().zero_()
    out = {}
    for name, w in [('signed', b), ('absolute', b.abs())]:
        v = np.full(ctx.x.shape, -1e6, np.float32)
        v[:, active] = np.round((x @ w).cpu().numpy(), 12).astype(np.float32)
        out[name] = v
    return out


def pack(rows, mean, std, cm, cs):
    groups = np.concatenate([r['groups'] for r in rows])
    mask = np.arange(groups.max())[None] < groups[:, None]
    out = {'mask': torch.tensor(mask)}
    raw = np.concatenate([r['features'] for r in rows])
    z = np.zeros((*mask.shape, len(mean)), np.float32)
    z[mask] = np.clip((raw - mean) / std, -5, 5)
    out['x'] = torch.tensor(z)
    for key, dtype in [('old', bool), ('truth', np.float32), ('items', np.int64), ('pop', np.float32)]:
        z = np.zeros(mask.shape, dtype)
        z[mask] = np.concatenate([r[key] for r in rows])
        out[key] = torch.tensor(z)
    teachers = np.zeros((4, *mask.shape), np.float32)
    for i in range(4):
        teachers[i][mask] = np.concatenate([r['teachers'][i] for r in rows])
    out['teachers'] = torch.tensor(teachers)
    out['pool'] = out['mask'].clone()
    out['users'] = torch.arange(610).repeat(len(rows))
    out['context'] = torch.tensor(np.clip((np.concatenate([r['context'] for r in rows]) - cm) / cs, -5, 5).astype(np.float32))
    return out


def to_device(q):
    for stage in ['train', 'outer']:
        q[stage] = {k: v.cuda() for k, v in q[stage].items()}
        q[stage]['phi'] = phi(q[stage].pop('x'))
    q['init'] = q['init'].cuda()
    return q


def frozen(b):
    return b['old'] & ~((b['pop'] >= 1) & (b['pop'] <= 5))


@torch.no_grad()
def infer(m, b, seed_index):
    teacher = b['teachers'][seed_index]
    hold = frozen(b)
    value = torch.where(hold, teacher, m(b['phi'], b['users'], b['context']))
    torch.testing.assert_close(value[hold], teacher[hold], atol=0, rtol=0)
    return value.masked_fill(~b['pool'], -1e4).cpu().numpy()


def dense(value, b, mask, shape):
    u, j = np.nonzero(mask.cpu().numpy())
    items = b['items'].cpu().numpy()
    out = np.full(shape, -1e6, np.float32)
    out[u, items[u, j]] = value[u, j]
    return out


def compose(head, basehead, reference, eligible):
    return reference + .1 * (transform(head, eligible, 'rrf') - transform(basehead, eligible, 'rrf'))


def fit(q, seed, seed_index, epochs=100):
    torch.manual_seed(seed)
    m = Student(q['shape'][0], q['init'][seed_index])
    opt = torch.optim.Adam(m.parameters(), lr=.01)
    b = q['train']
    mask = b['pool']
    teacher = b['teachers'][seed_index]
    truth = b['truth'] * mask
    valid = truth.sum(1) > 0
    count = torch.zeros(610, device='cuda').scatter_add_(0, b['users'], valid.float())
    rng = np.random.default_rng(seed)
    boot = np.bincount(rng.integers(610, size=610), minlength=610)
    weight = torch.tensor(boot / boot.mean(), device='cuda', dtype=torch.float32)[b['users']] * valid / count[b['users']].clamp_min(1)
    hold = frozen(b)
    for _ in range(epochs):
        student = m(b['phi'], b['users'], b['context'])
        score = torch.where(hold, teacher, student).masked_fill(~mask, -1e4)
        ce = -(F.log_softmax(score, 1) * truth).sum(1) / truth.sum(1).clamp_min(1)
        mse = ((student - teacher).square() * b['old']).sum(1) / b['old'].sum(1).clamp_min(1)
        loss = ((ce + .1 * mse) * weight).sum() / weight.sum().clamp_min(1) + m.penalty()
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 100)
        opt.step()
    return m, float(loss.detach())
