import unittest
import numpy as np
from rs_project.rare_gate import promote,rank_scores
class RareGateChecks(unittest.TestCase):
    def test_only_eligible_tail_candidates_change(self):
        base=np.array([[9.,8.,7.,6.,5.,4.]])
        expert=np.array([[0.,1.,2.,10.,20.,50.]])
        seen=np.array([[1,0,0,0,0,0]],dtype=bool);counts=np.array([1,100,2,1,0,1])
        b,r=rank_scores(base,seen,counts>0)
        out=promote(base,expert,seen,counts,max_count=5,weight=1.,base_cutoff=3)
        np.testing.assert_array_equal(out[:,[0,1,4,5]],b[:,[0,1,4,5]])
        self.assertGreater(out[0,3],b[0,3]);self.assertTrue(np.isfinite(out).all())
        np.testing.assert_array_equal(promote(base,expert,seen,counts,5,0.,3),b)
if __name__=='__main__':unittest.main()
