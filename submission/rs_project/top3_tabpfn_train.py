"""Official TabPFN3.5-fast fine-tuning on recommendation relevance cases."""
from . import top3_tabpfn_dependencies as deps
import argparse,gc,json,os,time
from pathlib import Path
import numpy as np,torch
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
from tabpfn.finetuning import FinetunedTabPFNClassifier
from .data import load_data,sha256
from .evaluation import topk,ranking_metrics
from tabpfn.finetuning import finetuned_classifier as _ft_module
def deterministic_loss(*,logits_BLQ,targets_BQ):
    return torch.nn.functional.cross_entropy(logits_BLQ.transpose(1,2).reshape(-1,logits_BLQ.shape[1]),targets_BQ.reshape(-1))
_ft_module._compute_classification_loss=deterministic_loss



def fit(x,y,p,c,foundation,out,pilot):
    torch.manual_seed(p['seed']);m=FinetunedTabPFNClassifier(device='cuda:0',epochs=1 if pilot else c['epochs'],learning_rate=c['learning_rate'],validation_split_ratio=0,early_stopping=False,n_finetune_ctx_plus_query_samples=1024 if pilot else p['meta_rows'],finetune_ctx_query_split_ratio=.5,random_state=p['seed'],n_estimators_finetune=1,n_estimators_validation=1,n_estimators_final_inference=1,use_activation_checkpointing=True,use_lr_scheduler=False,save_checkpoint_interval=1,model_version=ModelVersion.V3_5_FAST,extra_classifier_kwargs={'model_path':foundation['path'],'n_preprocessing_jobs':1,'enable_torch_compile':False,'auto_scale_n_estimators':False});m.fit(x,y,output_dir=out);return m
