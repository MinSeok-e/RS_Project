import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .objective_bag_refit import SelectedModel,loss_value,predict


def dump(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')

def setup():
    assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True);torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)

def train(x,y,mask,ideal,ids,spec,seed,epochs):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);m=SelectedModel(spec).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001)
    for epoch in range(epochs):
        m.train();order=rng.permutation(ids)
        for start in range(0,len(order),16):
            ix=torch.tensor(order[start:start+16],device='cuda');loss=loss_value(m(x[ix],mask[ix]),y[ix],mask[ix],ideal[ix],spec['objective']);assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
    return m
