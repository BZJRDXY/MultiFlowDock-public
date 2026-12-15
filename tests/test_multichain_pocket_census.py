import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from audit_multichain_pocket_census import chain_neighborhood,angle_at_ligand,angle_view


class NeighborhoodTests(unittest.TestCase):
    def test_neighborhood_is_not_close_contact(self):
        x=chain_neighborhood(np.array([[6.,0,0]]),np.array([0]),np.zeros((1,3)))
        self.assertEqual(x['cutoffs']['4.0']['atoms'],0)
        self.assertEqual(x['cutoffs']['8.0']['residues'],1)

    def test_distinct_atom_and_residue_denominators(self):
        x=chain_neighborhood(np.array([[3.,0,0],[3.,1,0]]),np.array([5,5]),np.zeros((1,3)))
        self.assertEqual(x['cutoffs']['4.0'],dict(atoms=2,residues=1,ligand_atoms=1))

    def test_cutoff_inclusive(self):
        x=chain_neighborhood(np.array([[4.,0,0]]),np.array([0]),np.zeros((1,3)))
        self.assertEqual(x['cutoffs']['4.0']['atoms'],1)

    def test_opposite_and_same_side(self):
        zero=np.zeros(3)
        a=angle_at_ligand(np.array([1.,0,0]),np.array([-1.,0,0]),zero)
        self.assertEqual(angle_view(a),'OPPOSITE_SIDES_OF_LIGAND_CENTROID')
        b=angle_at_ligand(np.array([1.,0,0]),np.array([2.,.01,0]),zero)
        self.assertEqual(angle_view(b),'SAME_SIDE_OF_LIGAND_CENTROID')

    def test_missing_reference_not_zero_distance(self):
        x=chain_neighborhood(np.empty((0,3)),np.empty(0,dtype=int),np.zeros((1,3)))
        self.assertIsNone(x['min_ligand_distance_A'])
        self.assertIsNone(angle_at_ligand(np.zeros(3),np.ones(3),np.zeros(3)))


if __name__=='__main__':unittest.main()
