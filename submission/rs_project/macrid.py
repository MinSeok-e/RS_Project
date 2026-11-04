"""MacridVAE port for the submitted model.

Reference: https://jianxinma.github.io/disentangle-recsys.html (author TF code).
Uses soft concept assignments at inference, input dropout, normalized posterior
means and the author's variance-only KL. Competition ratings are all positive.
"""
import torch
from torch import nn
from torch.nn import functional as F

class MacridVAE(nn.Module):
    """Torch port of Jianxin Ma's TF author code; soft assignments at inference."""
    def __init__(self, n_items, dim=100, concepts=7, dropout=.5,
                 temperature=.1, prior_std=.075, gumbel=True):
        super().__init__()
        self.dim, self.concepts = dim, concepts
        self.dropout, self.temperature, self.prior_std = dropout, temperature, prior_std
        self.gumbel = gumbel
        self.items = nn.Parameter(torch.empty(n_items, dim))
        self.prototypes = nn.Parameter(torch.empty(concepts, dim))
        self.encoder1 = nn.Linear(n_items, dim)
        self.encoder2 = nn.Linear(dim, 2*dim)
        for p in [self.items, self.prototypes, self.encoder1.weight, self.encoder2.weight]:
            nn.init.xavier_uniform_(p)
        for p in [self.encoder1.bias, self.encoder2.bias]:
            nn.init.trunc_normal_(p, std=.001, a=-.002, b=.002)

    def assignments(self, hard=False):
        logits = F.normalize(self.items, dim=-1) @ F.normalize(self.prototypes, dim=-1).T / self.temperature
        if self.training and self.gumbel:
            return F.gumbel_softmax(logits, tau=1., hard=False, dim=-1)
        if hard:
            return F.one_hot(logits.argmax(-1), self.concepts).to(logits.dtype)
        return logits.softmax(-1)

    def forward(self, x, hard=False):
        assignment = self.assignments(hard=hard)
        directions = F.normalize(self.items, dim=-1)
        components, kls = [], []
        for k in range(self.concepts):
            inp = F.normalize(x * assignment[:, k], dim=-1)
            h = torch.tanh(self.encoder1(F.dropout(inp, self.dropout, self.training)))
            mu, minus_logvar = self.encoder2(h).chunk(2, -1)
            mu = F.normalize(mu, dim=-1)
            logvar = -minus_logvar
            z = mu + self.prior_std * (.5*logvar).exp() * torch.randn_like(mu) if self.training else mu
            logits = F.normalize(z, dim=-1) @ directions.T / self.temperature
            mass = assignment[:, k]
            logmass = torch.where(mass > 0, mass.clamp_min(1e-30).log(), -torch.inf)
            components.append(logits + logmass)
            kls.append(.5*(logvar.exp() - logvar - 1).sum(-1))
        return torch.logsumexp(torch.stack(components), dim=0), torch.stack(kls).sum(0)

    def l2(self):
        return sum(p.square().sum() for p in [self.items, self.prototypes, self.encoder1.weight, self.encoder2.weight])
