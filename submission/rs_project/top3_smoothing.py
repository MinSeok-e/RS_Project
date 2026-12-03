import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def rrf(score,eligible):
    order=np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable');rank=np.empty_like(order);np.put_along_axis(rank,order,np.arange(score.shape[1])[None],1);return np.where(eligible,1/(61+rank),0.)
