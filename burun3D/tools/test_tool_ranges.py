"""Linear morph limits must avoid folds throughout the slider interval."""
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from backend.app.nose.regions import _safe_linear_range


class ToolRangeTests(unittest.TestCase):
    def test_catches_interior_fold_even_if_endpoint_is_upright(self):
        vertices=np.array([[0.,0,0],[1.,0,0],[0.,1,0]])
        faces=np.array([[0,1,2]])
        tool={'idx':[1,2],'d':[[-1/3,0,0],[0,-1/5,0]],'scale':1.}
        lo,hi=_safe_linear_range(vertices,faces,tool,-5,6)
        self.assertEqual(lo,-5)
        self.assertLess(hi,3)
        self.assertGreaterEqual(hi,2.8)
        self.assertGreater((1-hi/3)*(1-hi/5),0)
        self.assertGreater((1-6/3)*(1-6/5),0)
        self.assertLess((1-4/3)*(1-4/5),0)

    def test_translation_preserves_original_range(self):
        vertices=np.array([[0.,0,0],[1.,0,0],[0.,1,0]])
        tool={'idx':[0,1,2],'d':[[1,0,0]]*3,'scale':1.}
        self.assertEqual(_safe_linear_range(vertices,np.array([[0,1,2]]),tool,-5,5),(-5,5))


if __name__=='__main__':unittest.main()
