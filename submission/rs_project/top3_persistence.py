import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def save_context(model,path):
    cache=model.model_kv_cache_
    model.model_kv_cache_=None
    try:
        model.save(path,save_model_weights=False,save_training_data=True,save_kv_cache=False)
    finally:
        model.model_kv_cache_=cache
    assert Path(path).stat().st_size<256_000_000, 'Unexpectedly large context checkpoint'
