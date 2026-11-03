import unittest
import torch
from rs_project.rare_ranking import frequency_ranking_loss
from rs_project.neural_ranker import ranking_loss

class RareRankingChecks(unittest.TestCase):
    def test_zero_power_is_original_objective(self):
        s=torch.tensor([[.3,.8,-.2,-1e4],[.1,-.4,.6,.7]],requires_grad=True)
        y=torch.tensor([[1.,0.,1.,0.],[0.,1.,0.,0.]])
        m=torch.tensor([[1,1,1,0],[1,1,1,1]],dtype=torch.bool)
        p=torch.log1p(torch.tensor([[1.,9.,3.,0.],[4.,2.,7.,11.]]));idcg=torch.tensor([1.63,1.])
        for objective in ('list_ce','lambda20'):
            actual=frequency_ranking_loss(s,y,m,idcg,objective,p,0.)
            expected=ranking_loss(s,y,m,idcg,objective)
            torch.testing.assert_close(actual,expected)
            actual.backward(retain_graph=True);self.assertTrue(torch.isfinite(s.grad).all())
    def test_rare_positive_receives_more_gradient(self):
        s=torch.zeros((1,3),requires_grad=True);y=torch.tensor([[1.,1.,0.]])
        m=torch.ones_like(y,dtype=torch.bool);p=torch.log1p(torch.tensor([[1.,100.,5.]]))
        loss=frequency_ranking_loss(s,y,m,torch.ones(1),'list_ce',p,.5)
        loss.backward();self.assertLess(float(s.grad[0,0]),float(s.grad[0,1]))

if __name__=='__main__':unittest.main()
