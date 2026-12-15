"""Do not confuse changed measured labels with duplicated build provenance."""
import hashlib
import json

import torch

from scripts.prepare_static_all_existing_pt import equivalent_builds


def make_sample(path, *, build, pose=1., diagnostic=0.):
    path.mkdir()
    metadata={'sample_uid':build, 'source_snapshot_uid':build, 'build_uid':build,
              'aidocking_source_build_uid':build, 'holo_pdb_id':'1abc'}
    (path/'meta.json').write_text(json.dumps(metadata))
    torch.save({'pos':torch.tensor([pose]), 'sample_uid':build,
                'torsion_v2_reachability':{'residual':diagnostic}},path/'target.pt')
    artifacts=[]
    for typ,name in [('source_metadata','meta.json'),('target_graph','target.pt')]:
        artifacts.append({'artifact_type':typ,'relative_path':name,
                          'content_sha256':hashlib.sha256((path/name).read_bytes()).hexdigest()})
    manifest={k:'fixed' for k in ('ligand_identity_uid','ligand_atom_order_uid',
               'protein_atom_order_uid','protein_residue_order_uid','canonical_seed_uid')}
    manifest['artifacts']=artifacts
    (path/'artifact_manifest.json').write_text(json.dumps(manifest))
    return path


def test_duplicate_build_metadata_and_unused_diagnostic(tmp_path):
    a=make_sample(tmp_path/'a',build='a')
    b=make_sample(tmp_path/'b',build='b',diagnostic=.1)
    assert equivalent_builds(a,b)


def test_changed_measured_coordinate_is_not_duplicate(tmp_path):
    a=make_sample(tmp_path/'a',build='a')
    b=make_sample(tmp_path/'b',build='b',pose=2.)
    assert not equivalent_builds(a,b)


def test_changed_chemical_identity_is_not_duplicate(tmp_path):
    a=make_sample(tmp_path/'a',build='a')
    b=make_sample(tmp_path/'b',build='b')
    m=json.loads((b/'artifact_manifest.json').read_text())
    m['ligand_identity_uid']='different'
    (b/'artifact_manifest.json').write_text(json.dumps(m))
    assert not equivalent_builds(a,b)
