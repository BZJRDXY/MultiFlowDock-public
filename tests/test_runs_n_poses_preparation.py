"""Small identity/metadata regression tests; run with task-owned temp storage."""
import os
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gemmi
import numpy as np
from tools.prepare_runs_n_poses import native_queries, plinder_discover, read_rnp_structure
from tools.continue_runs_n_poses_preparation import ahoj_candidates
from tools.run_runs_n_poses_full import query_map,reuse_records


class RunsNPosesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ["MFD_RNP_TEST_DIR"])
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def structures(self, *, changed=False, multiple=False):
        def create(path, processed):
            st=gemmi.Structure(); st.name="8abc"
            model=gemmi.Model("1"); chain=gemmi.Chain("1.X" if processed else "B")
            residue=gemmi.Residue(); residue.name="ETH"; residue.subchain="X"; residue.het_flag="H"
            residue.seqid=gemmi.SeqId(1 if processed else 301," ")
            for i,(name,element,xyz) in enumerate([
                ("C1","C",[0.,0.,0.]),("C2","C",[1.4,0.,0.]),("O1","O",[1.4,1.3,0.])]):
                atom=gemmi.Atom(); atom.name=name; atom.element=gemmi.Element(element)
                xyz=np.array(xyz)
                if processed: xyz=xyz @ np.array([[0,1,0],[-1,0,0],[0,0,1]]) + [10.,4.,3.]
                if changed and processed and i==2: xyz[2]+=1.
                atom.pos=gemmi.Position(*xyz); residue.add_atom(atom)
            chain.add_residue(residue)
            if multiple and not processed:
                second=residue.clone(); second.seqid=gemmi.SeqId(302," "); chain.add_residue(second)
            model.add_chain(chain); st.add_model(model)
            st.make_mmcif_document().write_file(str(path))
        raw=self.root / "raw_mmcif"; raw.mkdir()
        create(raw / "8abc.cif",False); create(self.root / "system.cif",True)
        return dict(case_id="example",ligand_instance_chain="1.X",components=[dict(ccd="ETH")],
                    system_path=str(self.root / "system.cif"))

    def test_recovers_author_position_not_rnp_position(self):
        row=self.structures()
        with patch("tools.prepare_dockgen_apo_comparison.download"):
            result=native_queries("8abc",[row],self.root)[0]
        self.assertEqual(result["ahoj_query"],"8abc B ETH 301")
        self.assertLess(result["named_atom_max_error_a"],1e-5)

    def test_changed_geometry_not_silently_same_instance(self):
        row=self.structures(changed=True)
        with patch("tools.prepare_dockgen_apo_comparison.download"):
            result=native_queries("8abc",[row],self.root)[0]
        self.assertIsNone(result["ahoj_query"])
        self.assertIn("GEOMETRY",result["error"])

    def test_nonunique_native_instance_is_review(self):
        row=self.structures(multiple=True)
        with patch("tools.prepare_dockgen_apo_comparison.download"):
            result=native_queries("8abc",[row],self.root)[0]
        self.assertIsNone(result["ahoj_query"])
        self.assertIn("NOT_UNIQUE",result["error"])

    def test_valid_source_not_rewritten(self):
        self.structures(); path=self.root / "system.cif"; before=path.read_bytes()
        st,actual,repair=read_rnp_structure(path,self.root / "derived")
        self.assertIsNone(repair); self.assertEqual(path,actual); self.assertEqual(before,path.read_bytes())

    def test_multiline_metadata_atom_loop_preserved(self):
        self.structures(); path=self.root / "system.cif"
        original=path.read_text()
        text=original.replace("data_8abc\n","data_8abc\n_chem_comp.name \"ethyl\nalcohol\"\n")
        path.write_text(text); before=path.read_bytes()
        st,actual,repair=read_rnp_structure(path,self.root / "derived")
        self.assertEqual(repair["joined_lines"],1); self.assertEqual(before,path.read_bytes())
        self.assertEqual(original[original.index("_atom_site."):], actual.read_text()[actual.read_text().index("_atom_site."):])

    def test_plinder_exact_system_and_independent_entry_only(self):
        targets=[dict(case_id="a",system_id="8abc__1__1.A__1.X",pdb_id="8abc",proper=True,status="EXPERIMENTAL_TARGET_LOCATED"),
                 dict(case_id="b",system_id="8def__1__1.A__1.Y",pdb_id="8def",proper=True,status="EXPERIMENTAL_TARGET_LOCATED")]
        links=[dict(reference_system_id=targets[0]["system_id"],id="7abc_A",kind="apo"),
               dict(reference_system_id=targets[0]["system_id"],id="8abc_A",kind="apo")]
        with patch("multiflowdock.plinder_apo_discovery.parquet_schema_names",return_value=["reference_system_id","id","kind"]),\
             patch("multiflowdock.plinder_apo_discovery.read_filtered_parquet",return_value=links) as read:
            rows,summary=plinder_discover(targets,self.root,self.root)
        self.assertEqual(read.call_args.kwargs["filter_values"],[r["system_id"] for r in targets])
        self.assertEqual(len(rows),1); self.assertEqual(rows[0]["apo_id"],"7abc_A")
        self.assertEqual(summary["linked_systems"],1); self.assertEqual(summary["pt_count"],0)

    def test_ahoj_author_namespace_and_duplicate_source_rows(self):
        record=dict(status='QUERY_COMPLETE_CANDIDATES_NOT_ADMITTED',query='8abc A ETH 301',
            case_ids=['site_a'],output='query_output',apo_rows=[dict(apo_chain='7xyzAA',RMSD='9'),
                dict(apo_chain='7xyzAA',RMSD='2'),dict(apo_chain='8abcA')])
        candidates,review=ahoj_candidates([record])
        self.assertEqual(len(candidates),1);self.assertFalse(review)
        self.assertEqual(candidates[0]['apo_id'],'7xyz_AA')
        self.assertEqual(candidates[0]['chain_namespace'],'author')
        self.assertEqual(candidates[0]['metadata']['RMSD'],'9') # not closest-holo selection

    def test_ahoj_malformed_or_timed_out_not_admitted(self):
        candidates,review=ahoj_candidates([
            dict(status='QUERY_COMPLETE_CANDIDATES_NOT_ADMITTED',query='8abc A ETH 301',
                case_ids=['a'],output='query_output',apo_rows=[dict(apo_chain='-')]),
            dict(status='QUERY_TIMEOUT_RETRY_REQUIRED',query='8abc A ETH 301',
                case_ids=['a'],output='query_output',apo_rows=[dict(apo_chain='7xyzA')])])
        self.assertFalse(candidates);self.assertEqual(len(review),1)

    def test_extension_excludes_previous_attempts_and_zero_means_all(self):
        from tools.prepare_runs_n_poses_pilot_pairs import main
        prep=self.root/'prep';prep.mkdir()
        (prep/'apo_candidates.jsonl').write_text(json.dumps(dict(case_id='old',apo_id='7abc_A'))+'\n')
        (prep/'targets.jsonl').write_text(json.dumps(dict(case_id='old'))+'\n')
        old=self.root/'old.jsonl';old.write_text(json.dumps(dict(case_id='old',status='PREPARED_NOT_PT'))+'\n')
        out=self.root/'new'
        with patch('sys.argv',['pairs','--preparation',str(prep),'--output-dir',str(out),
                '--count','0','--max-targets','0','--exclude-attempts',str(old)]),\
                patch('tools.prepare_runs_n_poses_pilot_pairs.attempt') as attempt:
            main()
        attempt.assert_not_called()
        self.assertEqual(json.loads((out/'status.json').read_text())['attempted'],0)

    def test_full_query_reuse_covers_all_exact_native_cases(self):
        native=[dict(case_id='site_a',ahoj_query='8abc A ETH 301'),
                dict(case_id='site_b',ahoj_query='8abc A ETH 301'),
                dict(case_id='ambiguous',ahoj_query=None)]
        mapping=query_map(native)
        record=dict(query='8abc A ETH 301',case_ids=['site_a'],status='QUERY_COMPLETE_CANDIDATES_NOT_ADMITTED')
        reused=reuse_records([record],mapping)
        self.assertEqual(reused[0]['case_ids'],['site_a','site_b'])
        self.assertEqual(reused[0]['original_case_ids'],['site_a'])
        self.assertNotIn('ambiguous',sum(mapping.values(),[]))


if __name__=="__main__": unittest.main()
