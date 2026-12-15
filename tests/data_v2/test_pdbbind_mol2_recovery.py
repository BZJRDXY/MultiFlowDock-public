from pathlib import Path
import numpy as np
import pytest
import json
import shutil
from rdkit import Chem
from multiflowdock.data_v2.pdbbind_mol2_recovery import recover_from_mol2
from multiflowdock.data_v2.aidocking import read_admitted_ligand_pair, validate_identity_sdf_serialization_roundtrip

FIX=Path(__file__).parent/'fixtures/pdbbind_mol2_recovery'


def test_real_pair_recovers_without_moving_atoms(tmp_path):
    text,meta=recover_from_mol2(FIX/'6t6a_ligand.sdf',FIX/'6t6a_ligand.mol2')
    dst=tmp_path/'ligand.sdf';dst.write_text(text)
    source=Chem.MolFromMolBlock((FIX/'6t6a_ligand.sdf').read_text(),sanitize=False,removeHs=False)
    fixed=Chem.SDMolSupplier(str(dst),sanitize=True,removeHs=False)[0]
    xyz=np.array(source.GetConformer().GetPositions())[[a.GetIdx() for a in source.GetAtoms() if a.GetAtomicNum()>1]]
    np.testing.assert_allclose(fixed.GetConformer().GetPositions(),xyz,atol=0.000051,rtol=0)
    mol,identity,_,_=read_admitted_ligand_pair(dst,dst)
    validate_identity_sdf_serialization_roundtrip(mol,expected_identity=identity)
    assert meta['heavy_connectivity_preserved']
    with pytest.raises(ValueError,match='ALREADY_STRICT_VALID'):
        recover_from_mol2(dst,FIX/'6t6a_ligand.mol2')


def test_real_stereochemistry_loss_is_not_accepted():
    with pytest.raises(ValueError,match='CHEMISTRY_ROUNDTRIP_FAILED'):
        recover_from_mol2(FIX/'6e3p_ligand.sdf',FIX/'6e3p_ligand.mol2')


def test_mismatched_molecule_rejected():
    with pytest.raises(ValueError,match='COUNT_MISMATCH|CORRESPONDENCE'):
        recover_from_mol2(FIX/'6t6a_ligand.sdf',FIX/'6e3p_ligand.mol2')


def test_translated_source_is_not_aligned_away(tmp_path):
    mol=Chem.MolFromMolBlock((FIX/'6t6a_ligand.sdf').read_text(),sanitize=False,removeHs=False)
    for i,p in enumerate(mol.GetConformer().GetPositions()):mol.GetConformer().SetAtomPosition(i,p+[1.,0.,0.])
    path=tmp_path/'shifted.sdf'
    path.write_text(Chem.MolToMolBlock(mol,kekulize=False)+'\n$$$$\n')
    with pytest.raises(ValueError,match='CORRESPONDENCE'):
        recover_from_mol2(path,FIX/'6t6a_ligand.mol2')


def test_repair_batch_only_selects_ligand_failures_and_timeout(tmp_path):
    from tools.prepare_exported_pair_repairs import prepare
    cache=tmp_path/'datasets/cache/pdbbind_experimental_apo_111';cache.mkdir(parents=True)
    sources=[];problems=[]
    for target,stage,reason in [('6t6a','aidocking_admission','parse'),('6e3p','aidocking_admission','parse'),
                                ('5zk5','pt','PT_V2_SAMPLE_TIMEOUT'),('6nrh','pt','MAPPING'),('good','ok','ok')]:
        src=tmp_path/'source'/target;src.mkdir(parents=True)
        for role in ('apo','holo'):(src/f'{role}_protein.cif').write_text('structure')
        (src/'pair.json').write_text('{}')
        sdf=FIX/f'{target}_ligand.sdf' if stage=='aidocking_admission' else FIX/'6t6a_ligand.sdf'
        shutil.copy2(sdf,src/'holo_ligand.sdf')
        sources.append(dict(target_pdb_id=target,sample_dir=str(src)))
        if stage!='ok':problems.append(dict(sample=target,stage=stage,reason=reason))
        if stage=='aidocking_admission':
            raw=tmp_path/'datasets/raw/PDBbind_v2020'/target;raw.mkdir(parents=True)
            shutil.copy2(FIX/f'{target}_ligand.mol2',raw/f'{target}_ligand.mol2')
    listing=tmp_path/'source/list.jsonl';listing.write_text(''.join(json.dumps(r)+'\n' for r in sources))
    (cache/'full_build_summary.json').write_text(json.dumps(dict(source_samples=str(listing))))
    (cache/'problems.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in problems))
    old=(tmp_path/'source/6t6a/holo_ligand.sdf').read_bytes()
    repaired=prepare(tmp_path,'111','222')
    ready=[json.loads(s) for s in repaired.read_text().splitlines()]
    assert {r['target_pdb_id'] for r in ready}=={'6t6a','5zk5'}
    assert (tmp_path/'source/6t6a/holo_ligand.sdf').read_bytes()==old
    assert not (repaired.parent/'samples/good').exists()
    assert not (repaired.parent/'samples/6nrh').exists()
    with pytest.raises(FileExistsError):prepare(tmp_path,'111','222')
