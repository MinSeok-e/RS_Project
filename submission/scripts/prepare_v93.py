import json,os,ast
from pathlib import Path
import numpy as np
from submission.rs_project.data import load_data,sha256
assert os.getenv('SLURM_JOB_ID')
r=Path('report/submit93_confirmed_median');p=json.loads((r/'protocol.json').read_text());c=json.loads(Path(p['confirmation']).read_text());assert c['status']=='passed' and c['whole_recipe_seed_confirmation_passed'] and c['original_recipe_all6_stages_replayed_exactly'];assert p['selected_validation_ndcg20']>=p['automatic_anchor_ndcg20']+p['minimum_gain'];assert c['new_seed_gain_over_fixed621']>0
f=Path('report/submit_top3_20261203/full/features132.npz');a=json.loads(f.with_name('features132_audit.json').read_text());assert sha256(f)==a['sha256'];z=np.load(f);old=np.load('report/round668/features.npz');g=z['groups'];np.testing.assert_array_equal(g,np.r_[old['groups'],old['outer_users']+3050]);d=load_data('../data');truth=d.matrix(d.valid_rows,dtype=bool);np.testing.assert_array_equal(z['y'],np.r_[old['y'],truth[old['outer_users'],old['outer_items']]]);items=np.load('report/submit_top3_20261203/full/train_items.npy');ids=np.load('report/round855/identities.npz');np.testing.assert_array_equal(items,np.r_[ids['items'],ids['outer_items']]);assert len(np.unique(g))==3660
from submission.rs_project.confirmed_context import context as selected_context
scope={"context":selected_context}
rows=selected_context(old,"all",2020);np.testing.assert_array_equal(rows,np.load("report/round739/full/joint72_allqueries/context.npz")["rows"])
fullrows=scope['context'](z,'all',2020);np.savez_compressed(r/'full_context.npz',rows=fullrows,x=z['x'][fullrows,60:132],y=z['y'][fullrows])
sources=list(json.loads(Path('submission/configs/v93_sources.json').read_text()))
out=dict(status='passed',full_feature_sha256=sha256(f),context_sha256=sha256(r/'full_context.npz'),sampler_original_exact=True,historical_labels_and_identities_exact=True,train_shape=list(z['x'].shape),query_shape=list(z['outer_x'].shape),context_rows=len(fullrows),inputs={s:sha256(s) for s in sources},confirmation_sha256=sha256(p['confirmation']),protocol_sha256=sha256(r/'protocol.json'));r.joinpath('preflight.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
