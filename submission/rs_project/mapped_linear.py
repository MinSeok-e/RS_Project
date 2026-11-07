"""Selected explicit score calibrations and feature-dropout linear rankers."""
import torch
from .context_models import ContextLinear

def mapped(x,kind):
    if kind=='saturating':return torch.cat([x,torch.tanh(x)],dim=-1)
    if kind=='quadratic':return torch.cat([x,x.square().clamp_max(16)/4],dim=-1)
    return x

class MappedLinear(ContextLinear):
    def __init__(self,n_users,kind):
        if kind not in ['saturating','quadratic','dropout','smoothing']:raise ValueError(kind)
        self.kind=kind
        super().__init__(n_users,96 if kind in ['saturating','quadratic'] else 48,14,True)
    def forward(self,x,mask,users,context):
        if self.kind=='dropout' and self.training:x=torch.nn.functional.dropout(x,.15,True)
        return super().forward(mapped(x,self.kind),mask,users,context)
