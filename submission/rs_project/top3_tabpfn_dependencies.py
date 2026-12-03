"""Official TabPFN3.5 family with fixed historical contexts and exact replay."""
import argparse,gc,json,os,sys,time,hashlib,tempfile,tarfile,zipfile
from pathlib import Path
assert os.getenv('SLURM_JOB_ID')
os.environ['TABPFN_DISABLE_TELEMETRY']='1';os.environ['HF_HUB_OFFLINE']='1'
_dep_audit=json.loads(Path("report/round598/audit.json").read_text());_bundle=Path(_dep_audit["bundle"]);assert hashlib.sha256(_bundle.read_bytes()).hexdigest()==_dep_audit["bundle_sha256"];_local=Path(tempfile.mkdtemp(prefix="rs596_deps_"))
with tarfile.open(_bundle) as _tf:_tf.extractall(_local,filter="data")
_package_audit=json.loads(Path("report/round592/audit.json").read_text());_wheel=Path(_package_audit["wheel"]);assert hashlib.sha256(_wheel.read_bytes()).hexdigest()==_package_audit["wheel_sha256"]
with zipfile.ZipFile(_wheel) as _zf:_zf.extractall(_local)
sys.path.insert(0,str(_local))
import numpy as np,torch
from tabpfn import TabPFNClassifier
from .data import load_data,sha256
from .evaluation import topk,ranking_metrics


def choose(z,c,seed):
    rng=np.random.default_rng(seed);counts=np.bincount(z['groups']);starts=np.r_[0,np.cumsum(counts)];valid=[q for q in range(len(counts)) if np.any(z['y'][starts[q]:starts[q+1]]>0) and np.count_nonzero(z['y'][starts[q]:starts[q+1]]==0)>=7];queries=rng.choice(valid,c['rows']//8,False);rows=[]
    for q in queries:
        ix=np.arange(starts[q],starts[q+1]);yy=z['y'][ix];rows.append(int(rng.choice(ix[yy>0])));rows.extend(rng.choice(ix[yy==0],7,False).tolist())
    return rng.permutation(np.asarray(rows,np.int64))
