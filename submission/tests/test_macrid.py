"""MacridVAE equations and safe single-model export/upload behavior."""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from rs_project.macrid import MacridVAE
from scripts.kaggle_project import filename,publish,selected_models,digest

class FakeAPI:
    def __init__(self):self.rows=[];self.calls=0
    def competition_submissions(self,competition,page_number=1,page_size=100):return self.rows
    def competition_submit(self,path,description,competition,quiet=True):
        self.calls+=1
        row=SimpleNamespace(ref=42,file_name=Path(path).name,description=description,date='fixture',
                            status=SimpleNamespace(name='COMPLETE'),public_score='0.1',error_description='',team_name='fixture')
        self.rows.append(row);return SimpleNamespace(ref=42)

class MacridTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(4);torch.set_num_threads(2)
    def test_author_equations_against_numpy(self):
        m=MacridVAE(5,dim=3,concepts=2).double().eval()
        x=torch.tensor([[1.,0,1,0,0],[0,1,1,0,1]],dtype=torch.double)
        p={k:v.detach().numpy() for k,v in m.state_dict().items()}
        def norm(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
        items=norm(p['items']);logits=items@norm(p['prototypes']).T/.1
        assignment=np.exp(logits-logits.max(1,keepdims=True));assignment/=assignment.sum(1,keepdims=True)
        probabilities=np.zeros((2,5));kl=np.zeros(2)
        for k in range(2):
            h=np.tanh(norm(x.numpy()*assignment[:,k])@p['encoder1.weight'].T+p['encoder1.bias'])
            encoded=h@p['encoder2.weight'].T+p['encoder2.bias'];mean=norm(encoded[:,:3]);lv=-encoded[:,3:]
            probabilities+=np.exp(mean@items.T/.1)*assignment[:,k]
            kl+=.5*(np.exp(lv)-lv-1).sum(1)
        actual,actual_kl=m(x)
        np.testing.assert_allclose(actual.detach().numpy(),np.log(probabilities),atol=1e-10)
        np.testing.assert_allclose(actual_kl.detach().numpy(),kl,atol=1e-10)
        self.assertTrue(((m.assignments()>0)&(m.assignments()<1)).all())
    def test_empty_context_training_finite(self):
        m=MacridVAE(9,dim=4,concepts=3).train();scores,kl=m(torch.zeros(2,9))
        loss=scores.square().mean()+kl.mean();loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
    def test_one_upload_and_correct_versioned_name(self):
        params={'concepts':7,'dim':64,'epochs':150}
        self.assertEqual(filename(23,'macrid',params),'MinseokJeong_v23_MacridVAE_K7_d64_ep150.csv')
        self.assertEqual(selected_models({'submissions':{'macrid':{}}}),['macrid'])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'submissions').mkdir();path=root/'macrid.csv';path.write_text('mock fixture only')
            manifest={'run_id':'fixture','source_commit':'a'*40,'submissions':{'macrid':{'path':str(path),'sha256':digest(path),'parameters':params}}}
            api=FakeAPI()
            with contextlib.redirect_stdout(io.StringIO()):
                publish(api,root,manifest,'submit');publish(api,root,manifest,'submit')
            self.assertEqual(api.calls,1)
            self.assertEqual(len(api.rows),1)

if __name__=='__main__':unittest.main()
