"""Run the unchanged selected TabPFN fine-tuning recipe on full historical features."""
import json,sys
from pathlib import Path
from . import top3_tabpfn_oof as core
from .data import sha256
root=Path('report/submit_top3_20261203');fold=int(sys.argv[sys.argv.index('--fold')+1]);core.ROOT=root/'full'/f'pfn646fold{fold}';core.ROOT.mkdir(parents=True,exist_ok=False);p=json.loads(Path('submission/configs/top3_tabpfn.json').read_text());p['feature_path']=str(root/'full/features120.npz');p['feature_sha256']=sha256(p['feature_path']);(core.ROOT/'protocol.json').write_text(json.dumps(p,indent=2)+'\n');core.main()
