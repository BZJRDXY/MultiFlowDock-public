import json
from pathlib import Path
import tempfile
import unittest

import torch

from tools.build_terminal_affinity_pdbid_manifest import build, holo_pdb_id
from multiflowdock.data_v2.affinity import labeled_rows
from multiflowdock.models.terminal_affinity_scorer import (
    TerminalAffinityScorerConfig, TerminalAffinityValueScorer, terminal_affinity_loss)
from multiflowdock.models.terminal_affinity_endpoints import parameter_groups
from multiflowdock.models.terminal_affinity_typed import TerminalAffinityTypedScorer
from tools.resolve_terminal_affinity_holo_duplicates import coarse_molecule, fit, holo_pairs
from rdkit import Chem
import numpy as np


class PdbIdAffinityTests(unittest.TestCase):
    def test_same_holo_renumbering_is_not_structure_conflict(self):
        names=['ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE','LEU','LYS']
        x=np.random.default_rng(1).normal(size=(12,3))
        a=[f'A:{i}:_' for i in range(12)]; b=[f'A:{i+20}:_' for i in range(12)]
        def desc(keys):return dict(ca=dict(zip(keys,x)),native_ca=dict(zip(keys,x)),resname=dict(zip(keys,names)))
        pairs,method=holo_pairs(desc(a),desc(b))
        self.assertEqual(pairs,list(zip(a,b)))
        self.assertEqual(method,'near_complete_identical_native_holo_coordinates')

    def test_coarse_holo_ligand_check_ignores_charge_not_elements(self):
        self.assertEqual(coarse_molecule(Chem.MolFromSmiles('CN'))[1],
                         coarse_molecule(Chem.MolFromSmiles('C[NH3+]'))[1])
        self.assertNotEqual(coarse_molecule(Chem.MolFromSmiles('CN'))[1],
                            coarse_molecule(Chem.MolFromSmiles('CO'))[1])

    def test_joint_holo_alignment(self):
        x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        rotation=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        y=x@rotation+np.array([2.,3.,4.])
        r,t,rmsd=fit(x,y)
        self.assertLess(rmsd,1e-10)
        np.testing.assert_allclose(x@r+t,y,atol=1e-10)

    def test_cryptobench_uses_holo_not_apo(self):
        self.assertEqual(holo_pdb_id('CB_1arl_A_2ctc_A_HFA_A_309_R0001'),'2ctc')
        self.assertEqual(holo_pdb_id('1a14__1__2.A__2.G'),'1a14')

    def test_all_old_weights_and_value_type_outputs_preserved(self):
        cfg=TerminalAffinityScorerConfig(single_dim=8,pair_dim=8,ffn_dim=16,n_layers=1,dropout=0)
        old=TerminalAffinityValueScorer(cfg); new=TerminalAffinityTypedScorer(cfg)
        new.load_state_dict(old.state_dict(),strict=True)
        body=torch.randn(3,16); a=old._readout(body); b=new._readout(body)
        for k in ('p_affinity','affinity_type_logits','affinity_log_sigma'):
            torch.testing.assert_close(a[k],b[k])
        torch.testing.assert_close(b['affinity_sigma'],b['affinity_log_sigma'].exp())
        self.assertEqual(set(old.state_dict()),set(new.state_dict()))

    def test_pdb_join_all_labels_and_duplicate_pt_retention(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); index=root/'INDEX'
            index.write_text('1abc 2.0 2020 7.00 Kd=100nM\n2abc 2.0 2020 6.00 IC50=1uM\n3abc 2.0 2020 5.00 Ki>10uM\n')
            pt=root/'pt'; pt.mkdir(); samples=[]
            for i, raw in enumerate(['1abc','1abc__apo2','2abc','3abc','4abc']):
                directory=pt/'samples'/str(i); directory.mkdir(parents=True)
                (directory/'artifact_manifest.json').write_text(json.dumps({'ligand_identity_uid':'lig'+str(i)}))
                samples.append(dict(raw_sample_id=raw,sample_directory=str(i),sample_uid='sample'+str(i)))
            (pt/'root_manifest.json').write_text(json.dumps({'samples':samples}))
            manifest,summary=build(index,[pt])
            self.assertEqual(summary['training_pt_count'],4)
            self.assertEqual(summary['unique_pdb_count'],3)
            self.assertEqual(summary['endpoints'],{'Kd':2,'IC50':1,'Ki':1})
            self.assertEqual(summary['relations'],{'=':3,'>':1})
            self.assertTrue(all(r['split']=='train' for r in manifest['rows']))
            path=root/'manifest.json'; path.write_text(json.dumps(manifest))
            _,rows=labeled_rows(path); self.assertEqual(len(rows),4)
            manifest['rows'][0]['split']='test'; path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):labeled_rows(path)

    def test_binary_classifier_and_numeric_head_both_receive_gradients(self):
        torch.set_num_threads(2)
        model=TerminalAffinityValueScorer(TerminalAffinityScorerConfig(single_dim=8,pair_dim=8,ffn_dim=16,n_layers=1,dropout=0))
        out=model._readout(torch.randn(3,16))
        loss,stats=terminal_affinity_loss(out,torch.tensor([5.,6.,7.]),torch.ones(3,dtype=torch.bool),
            torch.tensor([0,1,2]),w_nll=.01,w_type=.03)
        loss.backward()
        self.assertGreater(float(model.type_head.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.value_head.weight.grad.abs().sum()),0)
        self.assertEqual(out['affinity_type_logits'].shape,(3,2))
        self.assertEqual(stats['label_n'],3)
        groups=parameter_groups(model)
        for head in (model.value_head,model.type_head):
            self.assertTrue(any(p is head.weight for p in groups[0]['params']))

    def test_pdb_only_status_requires_explicit_policy(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'manifest.json'
            row=dict(endpoint='IC50',p_value=6.,identity_status='pdb_id_only',split='train',type_class_id=2)
            path.write_text(json.dumps(dict(schema='terminal_affinity_labeled_pt_v1',rows=[row])))
            with self.assertRaises(ValueError):labeled_rows(path)


if __name__=='__main__':unittest.main()
