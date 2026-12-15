from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import gemmi
except Exception:  # pragma: no cover - exercised on the server environment
    gemmi = None


_NON_EXPERIMENTAL_METHOD_TOKENS = ("THEORETICAL", "PREDICTED", "MODEL")
_BACKBONE_ATOMS = frozenset(("N", "CA", "C"))


def _residue_key(row):
    return tuple(_clean_cif_value(row.get(k, "")) for k in
                 ("label_chain", "auth_chain", "auth_seq_id", "ins_code"))


def select_observed_atoms(atom_rows):
    """One model, one residue conformer; shared blank-alt atoms are retained."""
    if not atom_rows:
        return []
    model = str(atom_rows[0].get("model", "1"))
    groups = defaultdict(list)
    for row in atom_rows:
        if str(row.get("model", "1")) == model:
            groups[_residue_key(row)].append(row)
    selected = []
    for rows in groups.values():
        variants = defaultdict(list)
        for row in rows:
            variants[(row["comp_id"], row.get("alt_id", ""))].append(row)
        # Choose residue identity first, then one altloc by mean occupancy.
        identity = sorted({k[0] for k in variants}, key=lambda name: (
            -max(sum(_float_or_none(r.get("occupancy")) or 0 for r in v) / len(v)
                 for (n, a), v in variants.items() if n == name), name))[0]
        alts = [a for n, a in variants if n == identity and a]
        alt = min(alts, key=lambda a: (
            -sum(_float_or_none(r.get("occupancy")) or 0 for r in variants[identity, a])
            / len(variants[identity, a]), a)) if alts else ""
        atoms = {}
        for row in rows:
            if row["comp_id"] != identity or row.get("alt_id", "") not in {"", alt}:
                continue
            occ = _float_or_none(row.get("occupancy"))
            if occ is None or occ <= 0:
                continue
            if all(k in row for k in ("x", "y", "z")) and any(
                _float_or_none(row[k]) is None for k in ("x", "y", "z")
            ):
                continue
            atoms.setdefault(row["atom_name"], row)
        selected.extend(atoms.values())
    return selected


def _require_gemmi() -> None:
    if gemmi is None:
        raise RuntimeError("gemmi is required for experimental apo validation")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"JSONL_OBJECT_REQUIRED:{path}:line={line_no}")
            rows.append(row)
    return rows


def _clean_cif_value(value: Any) -> str:
    text = str(value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    return "" if text in {"", ".", "?"} else text


def _float_or_none(value: Any) -> float | None:
    text = _clean_cif_value(value)
    if not text:
        return None
    try:
        result = float(text)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def evaluate_chain_precheck(
    *,
    method_names: Sequence[str],
    atom_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    methods = sorted({_clean_cif_value(value) for value in method_names if _clean_cif_value(value)})
    experimental_ok = bool(methods) and not any(
        token in method.upper() for method in methods for token in _NON_EXPERIMENTAL_METHOD_TOKENS
    )
    residues: dict[tuple[str, str, str], set[str]] = {}
    occupancies: list[float] = []
    heavy_atom_n = 0
    for row in select_observed_atoms(atom_rows):
        if not row.get("is_protein", False):
            continue
        residue_key = (
            _clean_cif_value(row.get("auth_seq_id", "")),
            _clean_cif_value(row.get("ins_code", "")),
            _clean_cif_value(row.get("comp_id", "")),
        )
        atom_name = _clean_cif_value(row.get("atom_name", "")).upper()
        residues.setdefault(residue_key, set()).add(atom_name)
        if _clean_cif_value(row.get("element", "")).upper() not in {"H", "D"}:
            heavy_atom_n += 1
        occupancy = _float_or_none(row.get("occupancy"))
        if occupancy is not None:
            occupancies.append(occupancy)
    residue_n = len(residues)
    backbone_complete_n = sum(
        _BACKBONE_ATOMS.issubset(atom_names) for atom_names in residues.values()
    )
    backbone_complete_fraction = backbone_complete_n / residue_n if residue_n else 0.0
    occupancy_mean = sum(occupancies) / len(occupancies) if occupancies else None
    problems: list[str] = []
    if not methods:
        problems.append("EXPERIMENTAL_METHOD_MISSING")
    elif not experimental_ok:
        problems.append("NON_EXPERIMENTAL_STRUCTURE_METHOD")
    if residue_n == 0:
        problems.append("REQUESTED_AUTHOR_CHAIN_HAS_NO_PROTEIN_ATOMS")
    if heavy_atom_n == 0:
        problems.append("REQUESTED_AUTHOR_CHAIN_HAS_NO_HEAVY_ATOMS")
    return {
        "experimental_methods": methods,
        "experimental_method_ok": experimental_ok,
        "protein_residue_n": residue_n,
        "protein_heavy_atom_n": heavy_atom_n,
        "backbone_complete_residue_n": backbone_complete_n,
        "backbone_complete_fraction": backbone_complete_fraction,
        "atom_occupancy_mean": occupancy_mean,
        "raw_chain_precheck_pass": not problems,
        "problems": problems,
        "selected_model": str(atom_rows[0].get("model", "1")) if atom_rows else None,
        "model_n": len({str(r.get("model", "1")) for r in atom_rows}),
    }


def _entry_resolution(block: Any) -> float | None:
    values: list[float] = []
    for tag in (
        "_refine.ls_d_res_high",
        "_em_3d_reconstruction.resolution",
        "_reflns.d_resolution_high",
    ):
        for raw in block.find_values(tag):
            value = _float_or_none(raw)
            if value is not None and value > 0:
                values.append(value)
    return min(values) if values else None


def _entry_atom_rows(block: Any) -> list[dict[str, str]]:
    tags = {
        "auth_chain": "_atom_site.auth_asym_id",
        "group_pdb": "_atom_site.group_PDB",
        "auth_seq_id": "_atom_site.auth_seq_id",
        "ins_code": "_atom_site.pdbx_PDB_ins_code",
        "comp_id": "_atom_site.label_comp_id",
        "atom_name": "_atom_site.label_atom_id",
        "element": "_atom_site.type_symbol",
        "occupancy": "_atom_site.occupancy",
        "label_chain": "_atom_site.label_asym_id",
        "entity_id": "_atom_site.label_entity_id",
        "model": "_atom_site.pdbx_PDB_model_num",
        "alt_id": "_atom_site.label_alt_id",
        "x": "_atom_site.Cartn_x",
        "y": "_atom_site.Cartn_y",
        "z": "_atom_site.Cartn_z",
    }
    columns = {key: list(block.find_values(tag)) for key, tag in tags.items()}
    n = len(columns["auth_chain"])
    for optional, default in (("ins_code", ""), ("alt_id", ""), ("model", "1")):
        if not columns[optional]:
            columns[optional] = [default] * n
    lengths = {len(values) for values in columns.values()}
    if len(lengths) != 1:
        missing = [tags[key] for key, values in columns.items() if not values]
        raise ValueError(f"MMCIF_ATOM_SITE_COLUMN_LENGTH_MISMATCH:{sorted(lengths)}:missing={missing}")
    polymer_types = dict(zip(block.find_values("_entity_poly.entity_id"),
                             block.find_values("_entity_poly.type")))
    if not polymer_types:
        raise ValueError("MMCIF_POLYMER_TYPE_MISSING")
    rows = [
        {key: _clean_cif_value(columns[key][index]) for key in tags}
        for index in range(next(iter(lengths), 0))
    ]
    for row in rows:
        kind = _clean_cif_value(polymer_types.get(row["entity_id"], ""))
        row["is_polymer"] = bool(kind)
        row["is_protein"] = kind in {"polypeptide(L)", "polypeptide(D)"}
    return rows


def _category_records(block, category):
    """Preserve deposited optional evidence; absence is not negative evidence."""
    table = block.find_mmcif_category(category)
    names = [str(tag).split('.', 1)[1] for tag in table.tags]
    return [{name: _clean_cif_value(row[i]) for i, name in enumerate(names)}
              for row in table]


def read_cif_document(path):
    """Use Python gzip for Unicode paths unsupported by native gzopen on Windows."""
    import gzip
    path = Path(path)
    if path.suffix.lower() == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            return gemmi.cif.read_string(handle.read())
    return gemmi.cif.read(str(path))


def read_coordinate_structure(path):
    path = Path(path)
    if str(path).lower().endswith(('.cif.gz', '.mmcif.gz')):
        return gemmi.make_structure_from_block(read_cif_document(path).sole_block())
    return gemmi.read_structure(str(path))


def _load_entry(path: Path, expected_pdb_id: str) -> dict[str, Any]:
    _require_gemmi()
    doc = read_cif_document(path)
    if len(doc) != 1:
        raise ValueError(f"ENTRY_MMCIF_EXPECTED_ONE_BLOCK:{path}:blocks={len(doc)}")
    block = doc.sole_block()
    declared = _clean_cif_value(block.find_value("_entry.id") or block.name).lower()
    if declared.startswith("data_"):
        declared = declared[5:]
    if declared != expected_pdb_id:
        raise ValueError(
            f"ENTRY_MMCIF_ID_MISMATCH:{path}:actual={declared}:expected={expected_pdb_id}"
        )
    methods = [_clean_cif_value(value) for value in block.find_values("_exptl.method")]
    return {
        "methods": methods,
        "resolution_a": _entry_resolution(block),
        "atom_rows": _entry_atom_rows(block),
        "chemical_components": _category_records(block, '_chem_comp.'),
        "connections": _category_records(block, '_struct_conn.'),
        "polymer_entities": _category_records(block, '_entity_poly.'),
        "assemblies": _category_records(block, '_pdbx_struct_assembly.'),
        "assembly_generators": _category_records(block, '_pdbx_struct_assembly_gen.'),
        "assembly_operators": _category_records(block, '_pdbx_struct_oper_list.'),
    }


def resolve_chain_rows(entry, chain_id, *, namespace='auto'):
    if namespace not in {'auto', 'author', 'label'}:
        raise ValueError(f'UNKNOWN_CHAIN_NAMESPACE:{namespace}')
    rows = entry['atom_rows']
    if not rows:
        return [], 'MISSING'
    rows = [r for r in rows if r['model'] == entry['atom_rows'][0]['model']]
    author = {r['label_chain'] for r in rows if r['auth_chain'] == chain_id and r['is_protein']}
    label = {r['label_chain'] for r in rows if r['label_chain'] == chain_id and r['is_protein']}
    if namespace == 'auto' and author and label and author != label:
        return [], 'AUTHOR_LABEL_AMBIGUOUS'
    matched = author if namespace == 'author' else label if namespace == 'label' else author or label
    if len(matched) > 1:
        return [], 'MULTIPLE_POLYMER_SUBCHAINS'
    selected = [r for r in rows if r['label_chain'] in matched and r['is_protein']]
    source = ('MISSING' if not matched else
              'AUTHOR' if namespace != 'label' and author else 'LABEL')
    return selected, source


def _plinder_only_target_ids(candidate_root: Path) -> set[str]:
    result: set[str] = set()
    for entry in _read_jsonl(candidate_root / "plinder_only_candidate_manifest.jsonl"):
        for link in entry.get("links", []):
            result.add(str(link["target_pdb_id"]).strip().lower())
    return result


def _protein_residues(rows):
    residues = {}
    for row in select_observed_atoms(rows):
        if row.get("is_protein") and row["element"].upper() not in {"H", "D"}:
            key = _residue_key(row)
            residues.setdefault(key, {"key": key, "name": row["comp_id"], "atoms": {}})
            residues[key]["atoms"][row["atom_name"]] = [float(row[k]) for k in ("x", "y", "z")]
    return list(residues.values())


def _load_holo(sample_dirs, target):
    """Read the exact PDBbind ligand instance, preserving its coordinate frame."""
    if len(sample_dirs) != 1:
        raise ValueError(f"PDBBIND_SAMPLE_DIRECTORY_AMBIGUOUS_OR_MISSING:{target}:{len(sample_dirs)}")
    directory = sample_dirs[0]
    protein = directory / f"{target}_protein.pdb"
    ligand = directory / f"{target}_ligand.sdf"
    return load_holo_files(protein, ligand)


def load_holo_files(protein: Path, ligand: Path):
    """Read explicitly selected reference files without renaming dataset assets."""
    import numpy as np
    from rdkit import Chem
    # Python opens Unicode Windows paths correctly; RDKit's narrow filename
    # API can fail on the same valid file. The chemistry/coordinates are unchanged.
    with ligand.open('rb') as handle:
        mols = list(Chem.ForwardSDMolSupplier(handle, sanitize=False, removeHs=False))
    if len(mols) != 1 or mols[0] is None or not mols[0].GetNumConformers():
        raise ValueError(f"PDBBIND_LIGAND_INSTANCE_UNREADABLE_OR_AMBIGUOUS:{ligand}")
    mol = mols[0]
    xyz = np.asarray(mol.GetConformer().GetPositions())
    xyz = xyz[[a.GetAtomicNum() > 1 for a in mol.GetAtoms()]]
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError(f"PDBBIND_LIGAND_COORDINATES_INVALID:{ligand}")
    structure = gemmi.read_structure(str(protein))
    if not len(structure):
        raise ValueError(f"PDBBIND_PROTEIN_EMPTY:{protein}")
    chains = {}
    for chain in structure[0]:
        rows = []
        for residue in chain:
            info = gemmi.find_tabulated_residue(residue.name)
            if not info.is_amino_acid():
                continue
            for atom in residue:
                rows.append(dict(auth_chain=chain.name, label_chain=chain.name,
                    auth_seq_id=str(residue.seqid.num), ins_code=residue.seqid.icode.strip(),
                    comp_id=residue.name, atom_name=atom.name, is_protein=True,
                    alt_id=atom.altloc.replace('\x00', ''), model='1',
                    occupancy=atom.occ, element=atom.element.name,
                    x=atom.pos.x, y=atom.pos.y, z=atom.pos.z))
        if rows:
            chains.setdefault(chain.name, []).extend(rows)
    return {"chains": {c: _protein_residues(r) for c, r in chains.items()},
            "ligand_xyz": xyz, "protein_path": str(protein), "ligand_path": str(ligand)}


def _sequence(residues):
    return ''.join(gemmi.find_tabulated_residue(r['name']).one_letter_code.upper()
                   if gemmi.find_tabulated_residue(r['name']).is_amino_acid() else 'X'
                   for r in residues)


def compare_holo_chain(apo_residues, holo_residues, ligand_xyz, nonpolymer_rows,
                       pocket_cutoff_a=6.0, occupancy_cutoff_a=4.0,
                       return_transform=False, resolve_pocket_ambiguity=False):
    """Observed-sequence alignment and geometric measurements, no admission rule."""
    import numpy as np
    from Bio.Align import PairwiseAligner
    from scipy.spatial import cKDTree
    hs, aps = _sequence(holo_residues), _sequence(apo_residues)
    if not hs or not aps:
        raise ValueError("EMPTY_PROTEIN_SEQUENCE")
    aligner = PairwiseAligner(mode='global', match_score=2, mismatch_score=-1,
                              open_gap_score=-3, extend_gap_score=-0.5)
    alignments = iter(aligner.align(hs, aps))
    alignment = next(alignments)
    alternate = next(alignments, None)
    pairs = [(i, j) for (h0, h1), (a0, a1) in zip(*alignment.aligned)
             for i, j in zip(range(h0, h1), range(a0, a1))]
    mapped = dict(pairs)
    ligand_tree = cKDTree(ligand_xyz)
    pocket = [i for i, r in enumerate(holo_residues)
              if len(r['atoms']) and min(ligand_tree.query(list(r['atoms'].values()))[0]) <= pocket_cutoff_a]
    pocket_ambiguous = alternate is not None
    if alternate is not None and resolve_pocket_ambiguity:
        # Only clear ambiguity after exhausting all optima within a finite budget.
        # Repeats outside the pocket must not prevent a unique pocket transfer.
        reference = tuple(mapped.get(i) for i in pocket)
        current = alternate
        for _ in range(63):
            other = {i: j for (h0, h1), (a0, a1) in zip(*current.aligned)
                     for i, j in zip(range(h0, h1), range(a0, a1))}
            if tuple(other.get(i) for i in pocket) != reference:
                break
            current = next(alignments, None)
            if current is None:
                pocket_ambiguous = False
                break
    expected_n = sum(len(holo_residues[i]['atoms']) for i in pocket)
    present_n = sum(len(set(holo_residues[i]['atoms']) & set(apo_residues[mapped[i]]['atoms']))
                    for i in pocket if i in mapped)
    result = dict(alignment_score=float(alignment.score), alignment_ambiguous=alternate is not None,
        pocket_alignment_ambiguous=pocket_ambiguous,
        sequence_scope='observed_residues_not_full_construct',
        holo_observed_residue_n=len(hs), apo_observed_residue_n=len(aps),
        aligned_residue_n=len(pairs), identity_among_aligned=(sum(hs[i] == aps[j] and hs[i] != 'X'
        for i,j in pairs) / len(pairs) if pairs else 0),
        holo_observed_coverage=len(pairs)/len(hs), apo_observed_coverage=len(pairs)/len(aps),
        pocket_residue_n=len(pocket), pocket_mapped_residue_n=sum(i in mapped for i in pocket),
        pocket_backbone_complete_n=sum(i in mapped and _BACKBONE_ATOMS.issubset(
            apo_residues[mapped[i]]['atoms']) for i in pocket),
        pocket_same_named_heavy_atom_fraction=present_n/expected_n if expected_n else None,
        pocket_residue_mapping=[dict(holo_key=holo_residues[i]['key'],
            apo_key=apo_residues[mapped[i]]['key'] if i in mapped else None) for i in pocket],
        occupancy_status='UNRESOLVED_ALIGNMENT', nearby_nonwater_nonpolymer=[])
    ca_pairs = [(i,j) for i,j in pairs if 'CA' in holo_residues[i]['atoms']
                and 'CA' in apo_residues[j]['atoms'] and hs[i] == aps[j] and hs[i] != 'X']
    if pocket_ambiguous or len(ca_pairs) < 3 or not pocket:
        return result
    h = np.array([holo_residues[i]['atoms']['CA'] for i,j in ca_pairs])
    a = np.array([apo_residues[j]['atoms']['CA'] for i,j in ca_pairs])
    hc, ac = h-h.mean(0), a-a.mean(0)
    if np.linalg.matrix_rank(hc, tol=1e-6) < 2 or np.linalg.matrix_rank(ac, tol=1e-6) < 2:
        result['occupancy_status'] = 'UNRESOLVED_DEGENERATE_FIT'
        return result
    u, _, vt = np.linalg.svd(hc.T @ ac)
    correction = np.diag([1.,1.,np.linalg.det(u@vt)])
    rotation = u @ correction @ vt
    result['ca_alignment_rmsd_a'] = float(np.sqrt(np.mean(np.sum((hc@rotation-ac)**2, axis=1))))
    # Occupancy concerns this pocket, not a distant moving domain. Retain the
    # global fit only as a structural-change measurement.
    local_pairs = [(i, j) for i, j in ca_pairs if i in pocket]
    if len(local_pairs) < 3:
        result['occupancy_status'] = 'UNRESOLVED_INSUFFICIENT_POCKET_FIT'
        return result
    h = np.array([holo_residues[i]['atoms']['CA'] for i,j in local_pairs])
    a = np.array([apo_residues[j]['atoms']['CA'] for i,j in local_pairs])
    hc, ac = h-h.mean(0), a-a.mean(0)
    if np.linalg.matrix_rank(hc, tol=1e-6) < 2 or np.linalg.matrix_rank(ac, tol=1e-6) < 2:
        result['occupancy_status'] = 'UNRESOLVED_DEGENERATE_POCKET_FIT'
        return result
    u, _, vt = np.linalg.svd(hc.T @ ac)
    rotation = u @ np.diag([1.,1.,np.linalg.det(u@vt)]) @ vt
    local_rmsd = float(np.sqrt(np.mean(np.sum((hc@rotation-ac)**2, axis=1))))
    result['pocket_ca_alignment_rmsd_a'] = local_rmsd
    if return_transform:
        result['pocket_transform'] = dict(rotation=rotation.tolist(),
                                        source_center=h.mean(0).tolist(),
                                        destination_center=a.mean(0).tolist())
    # A poor local fit makes the transferred ligand uninformative; it does not
    # disqualify the apo structure or suppress genuine conformational change.
    if local_rmsd > 2.0:
        result['occupancy_status'] = 'UNRESOLVED_POOR_POCKET_FIT'
        # A rigid ligand transfer is intentionally not fabricated for a large
        # conformational change.  Still record an apo-coordinate site screen
        # when the residue mapping itself is strong enough for that question.
        mapped_n = result['pocket_mapped_residue_n']
        mapped_fraction = mapped_n / result['pocket_residue_n'] if result['pocket_residue_n'] else 0.0
        backbone_fraction = result['pocket_backbone_complete_n'] / result['pocket_residue_n'] if result['pocket_residue_n'] else 0.0
        if (not result['pocket_alignment_ambiguous'] and mapped_fraction >= .8
                and backbone_fraction >= .8):
            mapped_atoms = []
            for holo_index in pocket:
                apo_index = mapped.get(holo_index)
                if apo_index is None:
                    continue
                mapped_atoms.extend(apo_residues[apo_index]['atoms'].values())
            if mapped_atoms:
                mapped_tree = cKDTree(mapped_atoms)
                hits = {}
                for row in select_observed_atoms(nonpolymer_rows):
                    if row['element'].upper() in {'H','D'} or row['comp_id'] in {'HOH','DOD','WAT'}:
                        continue
                    distance = float(mapped_tree.query(
                        [[float(row[k]) for k in ('x','y','z')]])[0][0])
                    if distance <= occupancy_cutoff_a:
                        key = (*_residue_key(row), row['comp_id'])
                        hits[key] = min(distance, hits.get(key, float('inf')))
                result['mapped_pocket_occupancy'] = {
                    'status': 'MAPPED_POCKET_NONPOLYMER_FOUND' if hits
                             else 'MAPPED_POCKET_NONPOLYMER_EMPTY',
                    'scope': 'mapped_apo_pocket_nonpolymer_screen_only',
                    'hits': [dict(residue_key=k, min_distance_a=v)
                             for k, v in sorted(hits.items())],
                }
        return result
    transformed = (ligand_xyz-h.mean(0))@rotation+a.mean(0)
    tree = cKDTree(transformed)
    hits = {}
    for row in select_observed_atoms(nonpolymer_rows):
        if row['element'].upper() in {'H','D'} or row['comp_id'] in {'HOH','DOD','WAT'}:
            continue
        dist = float(tree.query([float(row[k]) for k in ('x','y','z')])[0])
        if dist <= occupancy_cutoff_a:
            key = (*_residue_key(row), row['comp_id'])
            hits[key] = min(dist, hits.get(key, float('inf')))
    result['nearby_nonwater_nonpolymer'] = [dict(residue_key=k, min_distance_a=v) for k,v in hits.items()]
    result['occupancy_status'] = 'NEARBY_NONWATER_FOUND' if hits else 'NONE_NEAR_TRANSFERRED_LIGAND'
    result['occupancy_scope'] = 'asymmetric_unit_selected_model_pocket_CA_fit_screen_only'
    return result


def _compare_holo(entry, chain_rows, holo):
    apo = _protein_residues(chain_rows)
    nonpolymer = [r for r in entry['atom_rows'] if not r['is_polymer']]
    first_model = entry['atom_rows'][0]['model']
    nonpolymer = [r for r in nonpolymer if r['model'] == first_model]
    comparisons = []
    for chain, residues in holo['chains'].items():
        measurements = compare_holo_chain(apo, residues, holo['ligand_xyz'], nonpolymer)
        if measurements['pocket_residue_n']:
            comparisons.append({'holo_author_chain_id': chain, **measurements})
    return dict(holo_protein_path=holo['protein_path'], holo_ligand_path=holo['ligand_path'],
        chain_comparisons=comparisons, primary_apo_selected=False,
        full_construct_match_verified=False,
        note='All holo contact-chain alternatives retained; PLINDER system and biological assembly still require reconciliation.')


def prevalidate_experimental_apo_candidates(
    *, candidate_root: str | Path, output_dir: str | Path,
    pdbbind_root: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(candidate_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"VALIDATION_OUTPUT_ALREADY_EXISTS:{output}")
    source_candidates = root / "source_ledger" / "plinder_apo_candidates.jsonl"
    mmcif_root = root / "candidate_mmcif"
    if not source_candidates.is_file():
        raise FileNotFoundError(source_candidates)
    if not mmcif_root.is_dir():
        raise FileNotFoundError(mmcif_root)

    selected_targets = _plinder_only_target_ids(root)
    candidates = [
        row
        for row in _read_jsonl(source_candidates)
        if str(row.get("target_pdb_id", "")).strip().lower() in selected_targets
    ]
    if not candidates:
        raise ValueError("NO_PLINDER_ONLY_CANDIDATES_FOR_PREVALIDATION")

    _require_gemmi()
    holo_locations = {}
    if pdbbind_root is not None:
        import numpy
        import scipy.spatial
        from Bio.Align import PairwiseAligner
        from rdkit import Chem
        from .plinder_apo_discovery import locate_pdbbind_sample_dirs
        holo_locations, _ = locate_pdbbind_sample_dirs(pdbbind_root, sorted(selected_targets))
    output.mkdir(parents=True)

    def save_row(row):
        result_rows.append(row)
        with (output / 'candidate_prevalidation.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n')
            handle.flush()

    entry_cache: dict[str, dict[str, Any]] = {}
    chain_cache: dict[tuple[str, str], dict[str, Any]] = {}
    entry_errors = {}
    holo_cache = {}
    result_rows: list[dict[str, Any]] = []
    for candidate in candidates:
        apo_id = str(candidate.get("apo_pdb_id_hint", "")).strip().lower()
        chain_id = str(candidate.get("apo_chain_id_hint", "")).strip()
        path = mmcif_root / f"{apo_id}.cif.gz"
        if apo_id not in entry_cache and apo_id not in entry_errors:
            try:
                entry_cache[apo_id] = _load_entry(path, apo_id)
            except Exception as exc:
                entry_errors[apo_id] = f'{type(exc).__name__}:{exc}'
        if apo_id in entry_errors:
            save_row(dict(target_pdb_id=candidate['target_pdb_id'],
                candidate_id=candidate.get('candidate_id'), apo_pdb_id=apo_id,
                apo_author_chain_id=chain_id, raw_chain_precheck_pass=False,
                scientific_validation_state='ENTRY_READ_FAILED',
                problems=[entry_errors[apo_id]], primary_apo_selected=False))
            continue
        entry = entry_cache[apo_id]
        key = (apo_id, chain_id)
        chain_atom_rows, chain_namespace = resolve_chain_rows(entry, chain_id)
        if key not in chain_cache:
            precheck = evaluate_chain_precheck(
                method_names=entry["methods"], atom_rows=chain_atom_rows
            )
            if not chain_atom_rows:
                precheck["problems"].append(f"REQUESTED_CHAIN_{chain_namespace}")
                precheck["raw_chain_precheck_pass"] = False
            chain_cache[key] = precheck
        fields = candidate.get("plinder_link_fields", {})
        comparison = {'status': 'NOT_REQUESTED'}
        if pdbbind_root is not None and chain_cache[key]['raw_chain_precheck_pass']:
            target = candidate['target_pdb_id']
            try:
                if target not in holo_cache:
                    try:
                        holo_cache[target] = _load_holo(holo_locations.get(target, []), target)
                    except Exception as exc:
                        holo_cache[target] = exc
                if isinstance(holo_cache[target], Exception):
                    raise holo_cache[target]
                comparison = {'status': 'MEASURED', **_compare_holo(entry, chain_atom_rows, holo_cache[target])}
            except Exception as exc:
                comparison = {'status': 'UNRESOLVED', 'reason': f'{type(exc).__name__}:{exc}'}
        elif pdbbind_root is not None:
            comparison = {'status': 'RAW_CHAIN_UNAVAILABLE'}
        save_row(
            {
                "target_pdb_id": str(candidate["target_pdb_id"]).lower(),
                "reference_system_id": candidate.get("reference_system_id"),
                "candidate_id": candidate.get("candidate_id"),
                "apo_pdb_id": apo_id,
                "apo_author_chain_id": chain_atom_rows[0]['auth_chain'] if chain_atom_rows else None,
                "requested_apo_chain_id": chain_id,
                "chain_id_namespace": chain_namespace,
                "entry_mmcif_path": str(path),
                "resolution_a": entry["resolution_a"],
                "plinder_kind": fields.get("kind"),
                "plinder_protein_fident_weighted_sum": fields.get(
                    "protein_fident_weighted_sum"
                ),
                "plinder_protein_fident_qcov_weighted_sum": fields.get(
                    "protein_fident_qcov_weighted_sum"
                ),
                "plinder_pocket_fident": fields.get("pocket_fident"),
                "plinder_pocket_lddt": fields.get("pocket_lddt"),
                "plinder_fraction_reference_proteins_mapped": fields.get(
                    "fraction_reference_proteins_mapped"
                ),
                "plinder_fraction_model_proteins_mapped": fields.get(
                    "fraction_model_proteins_mapped"
                ),
                "plinder_sort_score": fields.get("sort_score"),
                **chain_cache[key],
                "scientific_validation_state": (
                    "RAW_CHAIN_PRECHECK_PASS_SCIENTIFIC_SELECTION_PENDING"
                    if chain_cache[key]["raw_chain_precheck_pass"]
                    else "RAW_CHAIN_PRECHECK_FAILED"
                ),
                "primary_apo_selected": False,
                "holo_comparison": comparison,
            }
        )
        if len(result_rows) % 50 == 0:
            print(f'[APO_VALIDATION_PROGRESS] completed={len(result_rows)}/{len(candidates)}', flush=True)

    states = Counter(row["scientific_validation_state"] for row in result_rows)
    passing_targets = {row["target_pdb_id"] for row in result_rows if row["raw_chain_precheck_pass"]}
    summary = {
        "execution_status": "COMPLETED_WITH_ERRORS" if entry_errors or any(
            r.get('holo_comparison', {}).get('status') == 'UNRESOLVED' for r in result_rows
        ) else "COMPLETE",
        "candidate_link_n": len(result_rows), "target_n": len(selected_targets),
        "unique_apo_pdb_entry_n": len(entry_cache) + len(entry_errors),
        "entry_read_failure_n": len(entry_errors),
        "unique_apo_pdb_chain_n": len({(r['apo_pdb_id'], r.get('requested_apo_chain_id', r['apo_author_chain_id'])) for r in result_rows}),
        "raw_chain_precheck_pass_link_n": sum(r['raw_chain_precheck_pass'] for r in result_rows),
        "raw_chain_precheck_failed_link_n": sum(not r['raw_chain_precheck_pass'] for r in result_rows),
        "target_with_at_least_one_raw_chain_precheck_pass_n": len(passing_targets),
        "state_counts": dict(sorted(states.items())), "primary_apo_selected": False,
        "holo_comparison_requested": pdbbind_root is not None,
        "holo_comparison_counts": dict(Counter(r.get('holo_comparison', {}).get('status', 'ENTRY_READ_FAILED') for r in result_rows)),
        "remaining_validation": [
            "full-construct and PLINDER system/biological assembly reconciliation",
            "interpretation of observed pocket and transferred-ligand occupancy measurements",
            "primary experimental apo selection",
        ],
        "geometry_cutoffs_a": {"holo_pocket": 6.0, "transferred_ligand_neighborhood": 4.0},
        "alignment": {"mode": "global", "match": 2, "mismatch": -1, "open_gap": -3, "extend_gap": -0.5},
    }
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                  sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    return summary
