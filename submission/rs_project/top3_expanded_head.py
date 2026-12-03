import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .neural_ranker import QueryRanker


class Model(nn.Module):
    def __init__(self,c,mu,sd):
        super().__init__();self.common=c['features']=='common87';self.net=QueryRanker(87 if self.common else 108,c['hidden'],'deepset')
    def forward(self,x,mask):
        if self.common:x=torch.cat([x[...,:53],x[...,54:61],x[...,81:108]],-1)
        return self.net(x,mask).masked_fill(~mask,-1e4)
