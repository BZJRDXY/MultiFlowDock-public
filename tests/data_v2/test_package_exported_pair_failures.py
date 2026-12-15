import json
import pytest
from tools.package_exported_pair_failures import collect


def fixture(base):
    for ds in ('pdbbind_experimental_apo','posebusters_experimental_apo'):
        cache=base/'datasets/cache'/f'{ds}_123';cache.mkdir(parents=True)
        source=base/ds;source.mkdir()
        listing=source/'samples.jsonl'
        listing.write_text(json.dumps(dict(target_pdb_id='1abc',sample_dir=str(source)))+'\n')
        (cache/'full_build_summary.json').write_text(json.dumps(dict(source_samples=str(listing))))
        (cache/'problems.jsonl').write_text(json.dumps(dict(sample='1abc',stage='pt',reason='test'))+'\n')
        (source/'pair.json').write_text('{}')
    return base


def test_only_failed_structures_and_raw_ligands(tmp_path):
    fixture(tmp_path)
    raw=tmp_path/'datasets/raw/PDBbind_v2020/1abc';raw.mkdir(parents=True)
    (raw/'1abc_ligand.mol2').write_text('ligand')
    (raw/'2abc_ligand.sdf').write_text('unrelated')
    files,report=collect(tmp_path,'123')
    assert report['case_n']==2
    assert raw/'1abc_ligand.mol2' in files
    assert raw/'2abc_ligand.sdf' not in files
    assert report['missing_files']
    assert not report['raw_ligand_not_found']


def test_unresolved_failure_id_is_not_silently_dropped(tmp_path):
    fixture(tmp_path)
    path=tmp_path/'datasets/cache/pdbbind_experimental_apo_123/problems.jsonl'
    path.write_text(json.dumps(dict(sample='unknown',stage='pt',reason='test'))+'\n')
    with pytest.raises(ValueError,match='Cannot resolve'):
        collect(tmp_path,'123')
