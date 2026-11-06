"""Strongly shrunk per-user linear feature weights on past ranking queries."""
import torch
from torch import nn


class PersonalLinearStack(nn.Module):
    def __init__(self,n_users,n_features,personal=True):
        super().__init__();self.global_weight=nn.Parameter(torch.zeros(n_features));self.personal=personal
        if personal:self.user_weight=nn.Parameter(torch.zeros(n_users,n_features))
    def forward(self,x,mask,users):
        weights=self.global_weight[None]+self.user_weight[users] if self.personal else self.global_weight[None].expand(len(x),-1)
        return torch.einsum('qnf,qf->qn',x,weights).masked_fill(~mask,-1e4)
    def penalty(self,strength):
        value=.001*self.global_weight.square().sum()
        if self.personal:value=value+strength*self.user_weight.square().sum(1).mean()
        return value
