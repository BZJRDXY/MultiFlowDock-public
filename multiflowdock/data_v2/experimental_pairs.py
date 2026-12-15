"""Bridge verified native-frame CIF pairs to the existing AIDocking publisher.

No coordinate fitting, atom completion, ligand repair or seed generation here.
"""
import json
import re
import shutil
import string
from pathlib import Path

import gemmi
import numpy as np

from multiflowdock.data_v2.protein_components import normalize_protein_component
from multiflowdock.data_v2_candidate.discovery import (
    build_candidate_record, DiscoveryReason, register_dataset_adapter,
)


def parse_author_residue_id(value):
    """Preserve case-sensitive PDB insertion codes (SeqId(str) lowercases them)."""
    match=re.fullmatch(r'(-?\d+)([A-Za-z]?)',str(value))
    if not match:raise ValueError('UNSUPPORTED_AUTHOR_RESIDUE_ID:'+str(value))
    return int(match.group(1)),match.group(2) or '_'


def _pdb_component(source, destination, rename, *, label_mode):
    st=gemmi.read_structure(str(source))
    if len(st)!=1:
        raise ValueError('EXPECTED_SINGLE_EXPORTED_MODEL')
    model=gemmi.Model('1'); chains={k:gemmi.Chain(v) for k,v in rename.items()}
    found=set()
    for chain in st[0]:
        for residue in chain:
            key=residue.subchain if label_mode else chain.name
            if key not in chains:
                raise ValueError(f'UNMAPPED_EXPORTED_CHAIN:{key}')
            if not -999<=residue.seqid.num<=9999:
                raise ValueError('RESIDUE_NUMBER_NOT_PDB_REPRESENTABLE')
            chains[key].add_residue(residue.clone());found.add(key)
    if found!=set(rename):
        raise ValueError('MISSING_MAPPED_CHAIN')
    for key in sorted(chains,key=lambda k:rename[k]):model.add_chain(chains[key])
    output=gemmi.Structure();output.add_model(model)
    if sum(len(r) for c in model for r in c)>99999:
        raise ValueError('ATOM_COUNT_NOT_PDB_REPRESENTABLE')
    output.write_pdb(str(destination))
    # Check the format conversion before normal residue-altloc selection.
    def inventory(s):
        rows={}
        for c in s[0]:
            for r in c:
                for a in r:
                    key=(c.name,str(r.seqid),r.name,a.name,a.altloc,a.element.name)
                    if key in rows:raise ValueError('DUPLICATE_CONVERTED_ATOM')
                    rows[key]=[a.pos.x,a.pos.y,a.pos.z]
        return rows
    before=inventory(output);after=inventory(gemmi.read_structure(str(destination)))
    if before.keys()!=after.keys() or not before:
        raise ValueError('PDB_ATOM_IDENTITY_CHANGED')
    for k in before:
        if not np.isfinite(after[k]).all() or np.max(np.abs(np.array(before[k])-after[k]))>0.00051:
            raise ValueError('PDB_COORDINATE_CHANGED')
    normalized,report=normalize_protein_component(destination)
    if report.kept_atom_count==0:raise ValueError('EMPTY_NORMALIZED_PROTEIN')
    destination.write_bytes(normalized)
    return report.as_dict()


def prepare_pair(source, destination):
    """Publish a new normalized pair; never modify an exported source sample."""
    source=Path(source);destination=Path(destination)
    if destination.exists():raise ValueError('DESTINATION_EXISTS')
    pair=json.loads((source/'pair.json').read_text(encoding='utf-8'))
    mapping=pair['chain_mapping'] # holo author chain -> apo label chain
    if not mapping or len(set(mapping.values()))!=len(mapping):
        raise ValueError('NONINJECTIVE_PAIR_CHAIN_MAPPING')
    alphabet=string.ascii_uppercase+string.ascii_lowercase+string.digits
    if len(mapping)>len(alphabet):raise ValueError('TOO_MANY_PDB_CHAINS')
    # Input chain labels depend only on apo labels; holo names follow the
    # already validated correspondence rather than a new homomer assignment.
    apo_names={old:alphabet[i] for i,old in enumerate(sorted(mapping.values()))}
    holo_names={old:apo_names[apo] for old,apo in mapping.items()}
    destination.mkdir(parents=True)
    reports={}
    for role,rename,label in [('apo',apo_names,True),('holo',holo_names,False)]:
        reports[role]=_pdb_component(source/f'{role}_protein.cif',destination/f'{role}.pdb',rename,label_mode=label)
    from multiflowdock.coflowdock.apo2mol import read_residue_atom_table, _build_apo_holo_residue_mapping
    apo=read_residue_atom_table(destination/'apo.pdb');holo=read_residue_atom_table(destination/'holo.pdb')
    authority=pair.get('authoritative_target_residue_pairs')
    target_ids=None
    if authority is not None:
        # Target-only identity normalization. Input coordinates/numbering and
        # source CIFs stay unchanged; no holo information reaches apo features.
        native=gemmi.read_structure(str(source/'apo_protein.cif'))
        author_labels={c.name:next(iter({r.subchain for r in c})) for c in native[0]
                       if len({r.subchain for r in c})==1}
        def key(value,role):
            author,number=value.rsplit('_',1);num,icode=parse_author_residue_id(number)
            chain=(apo_names[author_labels[author]] if role=='apo' else holo_names[author])
            return (chain,num,icode)
        confirmed=[(key(a,'apo'),key(h,'holo')) for a,h in authority]
        target_ids=normalize_authoritative_target_ids(destination/'holo.pdb',apo,holo,confirmed)
        holo=read_residue_atom_table(destination/'holo.pdb')
    residue_map,meta=_build_apo_holo_residue_mapping(apo,holo,list(apo))
    if target_ids is not None:
        expected={a:a for a,_ in confirmed}
        if residue_map!=expected:
            raise ValueError('NORMALIZED_PT_MAPPER_DISAGREES_WITH_AUTHORITY')
    if any(a[0]!=h[0] for a,h in residue_map.items()):
        raise ValueError('PT_MAPPER_DISAGREES_WITH_CONFIRMED_CHAIN_PAIR')
    if set(meta['chain_map'])!=set(apo_names.values()):
        raise ValueError('PT_MAPPER_MISSING_CONFIRMED_CHAIN')
    shutil.copy2(source/'holo_ligand.sdf',destination/'ligand.sdf')
    result=dict(source_sample=str(source.resolve()),candidate_id=pair['candidate_id'],
        apo_label_to_pdb=apo_names,holo_author_to_pdb=holo_names,
        protein_normalization=reports,pt_mapping=meta,
        scope=pair.get('scope',''),status='PREPARED_NOT_YET_AIDOCKING_OR_PT')
    if target_ids is not None:
        result['target_residue_id_normalization']=target_ids
    (destination/'conversion.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def normalize_authoritative_target_ids(path, apo, holo, pairs):
    """Rename target residue keys from unique authority pairs, never move atoms.

    Unpaired targets receive keys disjoint from every apo key, preventing
    accidental same-number supervision. The unchanged 80% contract is required
    before invoking the ordinary exact-key mapper.
    """
    if not pairs or len({a for a,h in pairs})!=len(pairs) or len({h for a,h in pairs})!=len(pairs):
        raise ValueError('AUTHORITY_RESIDUE_PAIRS_NOT_INJECTIVE')
    for a,h in pairs:
        if (a not in apo or h not in holo or a[0]!=h[0] or
            apo[a]['resname']!=holo[h]['resname'] or
            not apo[a].get('has_ca') or not holo[h].get('has_ca')):
            raise ValueError('AUTHORITY_RESIDUE_IDENTITY_MISMATCH')
    if len(pairs)<20 or len(pairs)/len(apo)<0.8:
        raise ValueError('PT_MAPPING_CONTRACT_NOT_MET')
    renamed={h:a for a,h in pairs}
    occupied={chain:{k[1] for k in apo if k[0]==chain} for chain,_,_ in holo}
    for key in holo:
        if key in renamed:continue
        chain=key[0]
        number=next((n for n in range(9999,-1000,-1) if n not in occupied[chain]),None)
        if number is None:raise ValueError('NO_DISJOINT_PDB_TARGET_RESIDUE_ID')
        renamed[key]=(chain,number,'_');occupied[chain].add(number)
    st=gemmi.read_structure(str(path))
    before=[(c.name,r.name,a.name,a.altloc,a.element.name,list(a.pos)) for c in st[0] for r in c for a in r]
    seen=set()
    for chain in st[0]:
        for residue in chain:
            old=(chain.name,residue.seqid.num,residue.seqid.icode.strip() or '_')
            if old in seen or old not in renamed:raise ValueError('TARGET_RESIDUE_KEY_NOT_UNIQUE')
            seen.add(old);new=renamed[old]
            residue.seqid=gemmi.SeqId(new[1],new[2] if new[2]!='_' else ' ')
    if seen!=set(holo):raise ValueError('TARGET_RESIDUE_INVENTORY_CHANGED')
    st.write_pdb(str(path))
    after=gemmi.read_structure(str(path))
    inventory=[(c.name,r.name,a.name,a.altloc,a.element.name,list(a.pos)) for c in after[0] for r in c for a in r]
    if before!=inventory:raise ValueError('TARGET_ATOMS_OR_COORDINATES_CHANGED')
    return dict(protocol='sifts-target-only-residue-id-normalization-v1',
                mapped_n=len(pairs),unmapped_target_n=len(holo)-len(pairs),
                original_to_normalized=[dict(original=list(h),normalized=list(a)) for h,a in renamed.items()],
                coordinates_changed=False,input_changed=False)


class ExperimentalPairAdapter:
    protocol='experimental-export-pair-pdb-v1'
    def __init__(self,dataset_id):self.dataset_id=dataset_id
    def discover_sample(self,sample_dir,*,release):
        p=Path(sample_dir)
        meta=json.loads((p/'conversion.json').read_text(encoding='utf-8'))
        for name in ['apo.pdb','holo.pdb','ligand.sdf']:
            if not (p/name).is_file():raise ValueError(f'MISSING_PREPARED_ARTIFACT:{p/name}')
        return build_candidate_record(dataset=self.dataset_id,release=release,raw_sample_id=p.name,
            component_identity=meta['candidate_id'],component_identity_kind='VERIFIED_REFERENCE_LIGAND_INSTANCE',
            sample_uid_status='CANDIDATE_ONLY_COMPONENT_AUTHORITY_UNRESOLVED',reason=DiscoveryReason.OK,
            apo=p/'apo.pdb',apo_added=None,holo=p/'holo.pdb',ligand=p/'ligand.sdf',
            apo_candidates=[p/'apo.pdb'],holo_candidates=[p/'holo.pdb'],ligand_candidates=[p/'ligand.sdf'],
            dataset_adapter_protocol=self.protocol)


for dataset in ['pdbbind_experimental_apo','posebusters_experimental_apo']:
    register_dataset_adapter(ExperimentalPairAdapter(dataset))
