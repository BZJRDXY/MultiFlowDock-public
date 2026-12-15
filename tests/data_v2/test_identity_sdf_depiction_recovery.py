"""Identity serialization must preserve stereo without reading target geometry."""
import pytest
pytest.importorskip('rdkit')
from rdkit import Chem
from rdkit.Chem import AllChem
from multiflowdock.data_v2.aidocking import _identity_sdf_bytes, validate_identity_sdf_serialization_roundtrip


def test_already_representable_identity_bytes_unchanged():
    mol=Chem.MolFromSmiles('C[C@H](F)Cl')
    expected=(Chem.MolToMolBlock(mol)+'\n$$$$\n').encode()
    assert _identity_sdf_bytes(mol)==expected


def test_serialization_is_independent_of_observed_conformer():
    a=Chem.AddHs(Chem.MolFromSmiles('C[C@H](F)Cl'))
    assert AllChem.EmbedMolecule(a,randomSeed=12)==0
    a=Chem.RemoveHs(a);b=Chem.Mol(a)
    for i in range(b.GetNumAtoms()): b.GetConformer().SetAtomPosition(i,(i*17.0,-i*2.0,40.0))
    assert _identity_sdf_bytes(a)==_identity_sdf_bytes(b)


def test_graph_depiction_recovers_first_writer_stereo_loss(monkeypatch):
    mol=Chem.MolFromSmiles('C[C@H](F)Cl');writer=Chem.MolToMolBlock;calls=[]
    def broken_first(source,*args,**kwargs):
        calls.append(source.GetNumConformers())
        if len(calls)==1:
            source=Chem.Mol(source)
            Chem.RemoveStereochemistry(source)
        return writer(source,*args,**kwargs)
    monkeypatch.setattr(Chem,'MolToMolBlock',broken_first)
    payload=_identity_sdf_bytes(mol)
    validate_identity_sdf_serialization_roundtrip(mol,serialized_payload=payload)
    assert calls==[0,1]
