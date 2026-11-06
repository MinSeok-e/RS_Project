import unittest
import numpy as np
import torch
from rs_project.rating_targets import weighted_member_ce
from rs_project.query_stacking import user_folds, prediction_features
from rs_project.personal_linear_stack import PersonalLinearStack


class PersonalRatingTests(unittest.TestCase):
    def test_fractional_target_mass_and_empty_queries(self):
        score=torch.tensor([[[1.,2.],[0.,0.],[-10000.,-10000.]],[[1.,2.],[3.,1.],[-10000.,-10000.]]],requires_grad=True)
        target=torch.tensor([[.01,.04,0.],[0.,0.,0.]])
        expected=-(torch.log_softmax(score[0,:2],dim=0)*torch.tensor([[.2],[.8]])).sum(0).mean()
        loss=weighted_member_ce(score,target)
        torch.testing.assert_close(loss,expected);loss.backward()
        torch.testing.assert_close(score.grad[1],torch.zeros_like(score.grad[1]))

    def test_all_queries_of_user_share_crossfit_fold(self):
        users=np.tile(np.arange(610),6);folds=user_folds(users)
        for u in range(610):self.assertEqual(len(np.unique(folds[users==u])),1)
        self.assertEqual(len(np.unique(folds)),3)

    def test_meta_statistics_ignore_padding(self):
        mask=np.array([[True,True,False]])
        a=np.array([[[2.,1.],[1.,3.],[0.,0.]]],np.float32)
        expected,names=prediction_features(a,mask);a[0,2]=100000
        actual,_=prediction_features(a,mask)
        np.testing.assert_array_equal(actual,expected)
        self.assertTrue(np.isfinite(actual).all())

    def test_user_shrinkage_and_zero_global_weights(self):
        m=PersonalLinearStack(2,3)
        with torch.no_grad():m.user_weight[0]=1
        self.assertAlmostEqual(float(m.penalty(10)),15.)
        x=torch.ones(2,1,3);mask=torch.ones(2,1,dtype=torch.bool)
        torch.testing.assert_close(m(x,mask,torch.arange(2)),torch.tensor([[3.],[0.]]))

if __name__=='__main__':unittest.main()
