"""Recover locked apo pairs using deposited biological assemblies, not fitted copies."""
from pathlib import Path
import shutil
import numpy as np
import gemmi

from multiflowdock.experimental_apo_validation import read_coordinate_structure, read_cif_document


def build_assembly(source, assembly_id):
    """Return a complete deposited assembly and explicit source-copy correspondence."""
    structure = read_coordinate_structure(Path(source))
    assemblies = [a for a in structure.assemblies if a.name == assembly_id]
    if len(assemblies) != 1:
        raise ValueError('DEPOSITED_ASSEMBLY_NOT_UNIQUE')
    assembly = assemblies[0]
    model = gemmi.Model('1')
    copies = {}
    copy_n = 0
    atom_n = 0
    for gi, generator in enumerate(assembly.generators):
        for oi, operator in enumerate(generator.operators):
            # Gemmi expands the deposited operator expressions when reading mmCIF.
            one = gemmi.Assembly('one')
            gen = gemmi.Assembly.Gen()
            gen.chains = list(generator.chains)
            gen.subchains = list(generator.subchains)
            gen.operators.append(operator)
            one.generators.append(gen)
            part = gemmi.make_assembly(one, structure[0], gemmi.HowToNameCopiedChain.Dup)
            for chain in part:
                copy_n += 1
                if copy_n > 256:
                    raise ValueError('ASSEMBLY_OVER_256_CHAIN_COPIES')
                source_author = chain.name
                chain.name = f'C{copy_n}'
                renamed = {}
                for residue in chain:
                    old = residue.subchain
                    if old not in renamed:
                        new = f'S{len(copies)+1}'
                        renamed[old] = new
                        copies[new] = dict(source_label_chain=old, source_author_chain=source_author,
                            generated_author_chain=chain.name, generator_index=gi,
                            operator_index=oi, operator_name=operator.name,
                            rotation=operator.transform.mat.tolist(),
                            translation=operator.transform.vec.tolist())
                    residue.subchain = renamed[old]
                    atom_n += len(residue)
                if atom_n > 1000000:
                    raise ValueError('ASSEMBLY_OVER_ONE_MILLION_ATOMS')
                model.add_chain(chain)
    if not copies:
        raise ValueError('EMPTY_DEPOSITED_ASSEMBLY')
    expanded = structure.clone()
    for i in range(len(expanded)-1, -1, -1):
        del expanded[i]
    expanded.add_model(model)
    return expanded, copies


def write_assembly(source, assembly_id, path):
    expanded, copies = build_assembly(source, assembly_id)
    doc = read_cif_document(Path(source))
    block = doc.sole_block()
    generated_doc = expanded.make_mmcif_document()
    generated = generated_doc.sole_block()
    block.set_mmcif_category('_atom_site.', generated.get_mmcif_category('_atom_site.'))
    block.set_mmcif_category('_struct_asym.', generated.get_mmcif_category('_struct_asym.'))
    # The derived coordinates already realize this assembly; its identity operator
    # must not cause the original symmetry operations to be applied a second time.
    # Preserve deposited authority: native-interface mapping accepts only
    # author/software-defined assemblies. A derived description must not erase it.
    definitions = block.get_mmcif_category('_pdbx_struct_assembly.')
    ids = definitions.get('id', [])
    if assembly_id not in ids:
        raise ValueError('DEPOSITED_ASSEMBLY_DEFINITION_MISSING')
    details = definitions.get('details', [''] * len(ids))[ids.index(assembly_id)]
    block.set_mmcif_category('_pdbx_struct_assembly.', {'id':['1'], 'details':[details]})
    block.set_mmcif_category('_pdbx_struct_assembly_gen.', {
        'assembly_id':['1'], 'oper_expression':['1'], 'asym_id_list':[','.join(copies)]})
    operator = {'id':['1'], 'type':['identity operation']}
    for i in range(3):
        operator[f'vector[{i+1}]'] = ['0']
        for j in range(3):
            operator[f'matrix[{i+1}][{j+1}]'] = [str(int(i == j))]
    block.set_mmcif_category('_pdbx_struct_oper_list.', operator)
    # Replicate deposited connection records only within the same operation.
    conn = block.get_mmcif_category('_struct_conn.')
    transformed = {k:[] for k in conn}
    groups = {(v['generator_index'],v['operator_index']) for v in copies.values()}
    for gi, oi in sorted(groups):
        labels = {v['source_label_chain']:k for k,v in copies.items()
                  if (v['generator_index'],v['operator_index']) == (gi,oi)}
        for idx in range(len(conn.get('id',[]))):
            left = conn.get('ptnr1_label_asym_id',[])
            right = conn.get('ptnr2_label_asym_id',[])
            if not left or not right or left[idx] not in labels or right[idx] not in labels:
                continue
            for k, values in conn.items():
                value = values[idx]
                for n, old in [(1,left[idx]),(2,right[idx])]:
                    if k == f'ptnr{n}_label_asym_id': value = labels[old]
                    if k == f'ptnr{n}_auth_asym_id': value = copies[labels[old]]['generated_author_chain']
                if k == 'id': value = f'{value}_{gi}_{oi}'
                transformed[k].append(value)
    if conn:
        block.set_mmcif_category('_struct_conn.', transformed)
    doc.write_file(str(path))
    return dict(source_apo=str(Path(source).resolve()), assembly_id=assembly_id, copies=copies)


def verify_assembly_source(path, provenance):
    """Reconstruct from unmodified deposited source and compare all atom identities/xyz."""
    expected, copies = build_assembly(provenance['source_apo'], provenance['assembly_id'])
    if copies != provenance['copies']:
        raise ValueError('ASSEMBLY_SOURCE_CORRESPONDENCE_CHANGED')
    actual = read_coordinate_structure(Path(path))
    def inventory(st):
        if len(st) != 1:
            raise ValueError('ASSEMBLY_MODEL_COUNT')
        out = {}
        for c in st[0]:
            for r in c:
                for a in r:
                    key = (c.name,r.subchain,str(r.seqid),r.name,a.name,a.altloc,a.element.name)
                    if key in out:
                        raise ValueError('ASSEMBLY_DUPLICATE_ATOM')
                    out[key] = np.array([a.pos.x,a.pos.y,a.pos.z])
        return out
    e, a = inventory(expected), inventory(actual)
    if not e or e.keys() != a.keys():
        raise ValueError('ASSEMBLY_ATOM_IDENTITY_CHANGED')
    if any(not np.isfinite(a[k]).all() or np.linalg.norm(e[k]-a[k]) > 1e-4 for k in e):
        raise ValueError('ASSEMBLY_OPERATOR_COORDINATE_MISMATCH')


def materialize_assembly(job):
    from tools.closeout_experimental_apo_dataset import _load_job_holo
    from tools.expand_experimental_apo_candidates import review_entry
    from tools.refine_experimental_apo_results import export_selected_pair
    from tools.summarize_experimental_apo_readiness import classify_candidate
    from tools.run_experimental_apo_unresolved_recovery import write_json, write_jsonl
    from multiflowdock.apo_pair_export import validate_mapping, verify_pair
    selected = job['selected']
    holo = _load_job_holo(job)
    source = Path(selected['apo_path'])
    st = read_coordinate_structure(source)
    work = Path(job['work_dir'])
    allowed = {'READY_STRICT_CLEAN_SCREEN','READY_MAPPED_POCKET_EMPTY',
               'READY_NATIVE_SITE_CONTEXT','CONDITIONAL_SIMPLE_COMPONENT_REVIEW'}
    failures = []
    for index, assembly in enumerate(st.assemblies):
        folder = work/f'assembly_{index}'
        folder.mkdir()
        try:
            path = folder/'deposited_assembly.cif'
            provenance = write_assembly(source, assembly.name, path)
            verify_assembly_source(path, provenance)
            write_json(folder/'assembly_source.json', provenance)
            rows = review_entry(path, selected['apo_pdb_id'], selected['target_pdb_id'], holo, final_rescue=True)
            write_jsonl(folder/'reviewed_candidates.jsonl', rows)
            # Freeze original apo entry, source chain and holo anchor. Only an
            # explicit deposited copy of that source chain is a permitted anchor.
            anchors = [r for r in rows if
                r['selected_holo_author_chain_id'] == selected['selected_holo_author_chain_id']
                and provenance['copies'][r['apo_label_chain_id']]['source_label_chain'] == selected['apo_label_chain_id']]
            for row in anchors:
                try:
                    validate_mapping(row,holo)
                except ValueError:
                    continue
                if not row['sequence_pocket_eligible'] or classify_candidate(row) not in allowed:
                    continue
                row = dict(row, candidate_id=selected['candidate_id'],
                           source_candidate_id=selected['candidate_id'], assembly_source=provenance,
                           assembly_screen_tier=classify_candidate(row))
                row['contact_chain_mapping'] = dict(row['contact_chain_mapping'],
                    mapping_method_scope=row['contact_chain_mapping'].get('scope'),
                    scope='deposited_biological_assembly_contact_subcomplex')
                row.update({k:v for k,v in selected.items() if k.startswith('admission_')})
                sample = Path(export_selected_pair(folder,row,holo))
                counts = verify_pair(sample,row,holo)
                destination = Path(job['destination'])
                shutil.copytree(sample,destination)
                verify_pair(destination,row,holo)
                return dict(target_pdb_id=selected['target_pdb_id'],state='EXPORTED',
                    selected=row,sample_dir=str(destination),atom_counts=counts)
            failures.append(dict(assembly_id=assembly.name,reason='NO_ACCEPTABLE_LOCKED_ANCHOR',
                anchors=[dict(chain=r['apo_label_chain_id'],mapping=r.get('contact_chain_mapping'),
                              eligible=r['sequence_pocket_eligible'],tier=classify_candidate(r)) for r in anchors]))
        except Exception as exc:
            failures.append(dict(assembly_id=assembly.name,error=f'{type(exc).__name__}:{exc}'))
    write_json(work/'assembly_failures.json',failures)
    return dict(target_pdb_id=selected['target_pdb_id'],candidate_id=selected['candidate_id'],
        state='EXPORT_PENDING',errors=['NO_ACCEPTABLE_DEPOSITED_ASSEMBLY'],assembly_attempts=failures)
