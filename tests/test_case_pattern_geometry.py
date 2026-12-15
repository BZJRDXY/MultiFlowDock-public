import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from audit_allpt_case_patterns import fit_rigid, mapping_search, self_symmetries


class GeometryTests(unittest.TestCase):
    def test_proper_rigid(self):
        x=np.random.default_rng(2).normal(size=(50,3))
        r=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        error,rot,tr=fit_rigid(x,x@r+[1,2,3])
        self.assertLess(error,1e-12);self.assertGreater(np.linalg.det(rot),.999)

    def test_swapped_assembly(self):
        rng=np.random.default_rng(3);base=rng.normal(size=(50,3))
        xyz={str(i):base+v for i,v in enumerate([[0,0,0],[30,0,0],[0,20,0]])}
        other={'0':xyz['1'],'1':xyz['0'],'2':xyz['2']}
        result=mapping_search(xyz,other,[list(xyz)])
        self.assertGreater(result['original_A'],5);self.assertLess(result['best_found_A'],1e-10)
        self.assertEqual(result['fixed_points'],150)

    def test_full_receptor_symmetry(self):
        x=np.random.default_rng(4).normal(size=(50,3))+[10,0,0]
        r=np.diag([-1.,-1.,1.]);xyz={'a':x,'b':x@r}
        syms,capped=self_symmetries(xyz,[['a','b']])
        self.assertFalse(capped);self.assertEqual(len(syms),1)
        self.assertLess(syms[0]['rms_A'],1e-10)

    def test_unique_chain_breaks_symmetry(self):
        x=np.random.default_rng(4).normal(size=(50,3))+[10,0,0]
        xyz={'a':x,'b':x@np.diag([-1.,-1.,1.]),'unique':x+[0,40,0]}
        syms,_=self_symmetries(xyz,[['a','b'],['unique']])
        self.assertEqual(syms,[])


if __name__=='__main__':unittest.main()
