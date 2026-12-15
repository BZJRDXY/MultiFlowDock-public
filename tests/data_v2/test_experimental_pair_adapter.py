import json
from pathlib import Path
import gemmi
import pytest

from multiflowdock.data_v2.experimental_pairs import prepare_pair, ExperimentalPairAdapter
from tests.data_v2.test_apo_structure_closeout import export_fixture
from tools.refine_experimental_apo_results import export_selected_pair


def sample(tmp_path):
    holo,row=export_fixture(tmp_path)
    return Path(export_selected_pair(tmp_path,row,holo))


def test_conversion_adapter_preserves_sources_and_ligand(tmp_path):
    src=sample(tmp_path);before={p.name:p.read_bytes() for p in src.iterdir()}
    dest=tmp_path/'converted'
    report=prepare_pair(src,dest)
    assert report['pt_mapping']['chain_map']=={'A':'A'}
    assert report['apo_label_to_pdb']=={'B':'A'}
    assert (dest/'ligand.sdf').read_bytes()==before['holo_ligand.sdf']
    assert before=={p.name:p.read_bytes() for p in src.iterdir()}
    record=ExperimentalPairAdapter('pdbbind_experimental_apo').discover_sample(dest,release='test')
    assert record.docking_capability=='FLEXIBLE_APO_TO_HOLO'
    assert record.apo_candidate==str(dest/'apo.pdb')
    with pytest.raises(ValueError,match='DESTINATION_EXISTS'):prepare_pair(src,dest)


def test_multichain_names_follow_confirmed_mapping(tmp_path):
    src=sample(tmp_path)
    for filename in ['apo_protein.cif','holo_protein.cif']:
        st=gemmi.read_structure(str(src/filename))
        second=st[0][0].clone();second.name='LongChain'
        for r in second:
            r.subchain='SecondLabel'
            for a in r:a.pos.x+=30
        st[0].add_chain(second)
        st.make_mmcif_document().write_file(str(src/filename))
    pair=json.loads((src/'pair.json').read_text())
    pair['chain_mapping']={'A':'SecondLabel','LongChain':'B'}
    (src/'pair.json').write_text(json.dumps(pair))
    dest=tmp_path/'converted';r=prepare_pair(src,dest)
    assert r['holo_author_to_pdb']=={'A':'B','LongChain':'A'}
    assert r['pt_mapping']['chain_map']=={'A':'A','B':'B'}


def test_noninjective_mapping_fails_before_output(tmp_path):
    src=sample(tmp_path);p=src/'pair.json';v=json.loads(p.read_text())
    v['chain_mapping']={'A':'B','C':'B'};p.write_text(json.dumps(v))
    with pytest.raises(ValueError,match='NONINJECTIVE'):prepare_pair(src,tmp_path/'converted')
    assert not (tmp_path/'converted').exists()


def test_out_of_range_residue_not_silently_truncated(tmp_path):
    src=sample(tmp_path)
    st=gemmi.read_structure(str(src/'apo_protein.cif'));st[0][0][0].seqid=gemmi.SeqId(12345,' ')
    st.make_mmcif_document().write_file(str(src/'apo_protein.cif'))
    with pytest.raises(ValueError,match='NOT_PDB_REPRESENTABLE'):prepare_pair(src,tmp_path/'converted')
