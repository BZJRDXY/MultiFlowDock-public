import io
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
pytest.importorskip('rdkit')
gemmi = pytest.importorskip('gemmi')
from rdkit import Chem
from tools.build_dockgen_target_ligands import ccd_file, ORDERS
from tools.cryptobench_charge_recovery import recover_charges


def test_concurrent_ccd_downloads_have_independent_partial_files(tmp_path, monkeypatch):
    barrier = Barrier(2)
    def download(*args, **kwargs):
        barrier.wait(timeout=5)
        return io.BytesIO(b'data_TEST\n')
    monkeypatch.setattr('urllib.request.urlopen', download)
    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(lambda _: ccd_file('TEST', tmp_path), range(2)))
    assert all(p.read_bytes() == b'data_TEST\n' for p in paths)
    assert not list(tmp_path.glob('*.partial'))


def component(descriptors):
    block = gemmi.cif.Block('test')
    loop = block.init_loop('_pdbx_chem_comp_descriptor.', ['type','program','descriptor'])
    for program, smiles in descriptors:
        loop.add_row(['SMILES', program, gemmi.cif.quote(smiles)])
    return block


def test_unknown_charge_query_does_not_assert_neutral_valence():
    heavy=[('N','N','?','N')]
    charges, evidence = recover_charges(component([('p1','[NH4+]'),('p2','[NH4+]')]),heavy,ORDERS)
    assert charges=={'N':1}
    assert evidence['recovered_atoms']=={'N':1}


@pytest.mark.parametrize('descriptors', [[('p1','[NH4+]')], [('p1','[NH4+]'),('p2','N')]])
def test_charge_authority_must_be_independent_and_agree(descriptors):
    with pytest.raises(ValueError, match='AUTHORITY_NOT_UNIQUE_OR_INSUFFICIENT'):
        recover_charges(component(descriptors), [('N','N','?','N')], ORDERS)


def test_known_charge_is_not_replaced_by_descriptor():
    with pytest.raises(ValueError, match='AUTHORITY_NOT_UNIQUE_OR_INSUFFICIENT'):
        recover_charges(component([('p1','[NH4+]'),('p2','[NH4+]')]), [('N','N','0','N')], ORDERS)
