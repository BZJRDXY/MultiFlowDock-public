"""Raw-input inference preparation that reuses PT V2 production INPUT builders.

Users supply receptor coordinates and ligand chemistry. This module deliberately
never opens holo/target artifacts and never asks users to construct training PT.
"""
from __future__ import annotations

import gzip
import json
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import gemmi
import numpy as np
import torch
from rdkit import Chem, rdBase

from multiflowdock.chemistry.protein import AA20, RESNAME_MAP
from multiflowdock.chemistry.torsion_v2.identity import heavy_identity_in_source_order
from multiflowdock.chemistry.torsion_v2.topology import resolve_torsion_v2_protocol
from multiflowdock.data_v2.aidocking import (
    _write_identity_sdf,
    read_admitted_ligand_identity,
)
from multiflowdock.data_v2.experimental_pairs import _pdb_component
from multiflowdock.data_v2.loader import StrictPTV2Sample, _merge_input_payload
from multiflowdock.data_v2.pt_builder import (
    AnchorConfig,
    CanonicalConformerProtocol,
    _build_apo_only_protein_inputs,
    _input_graph,
    _to_torch_safe,
    build_ligand_static_chemistry,
)
from multiflowdock.data_v2.pt_schema_v2 import (
    LIGAND_STATIC_CHEMISTRY_PROTOCOL,
    PROTEIN_GEOMETRY_INPUT_PROTOCOL,
)
from multiflowdock.data_v2_candidate.identity import runtime_versions


@dataclass(frozen=True)
class ResolvedInputProtocol:
    conformer_protocol: CanonicalConformerProtocol
    esm_protocol: dict[str, object]
    report: dict[str, object]


@dataclass
class RawInput:
    sample: StrictPTV2Sample
    seed_mol: Chem.Mol
    normalized_to_original_chain: dict[str, str]
    report: dict
    normalized_residue_original_name: dict[tuple[str, int, str], str] = field(default_factory=dict)
    ligand_canonical_to_supplied_atom: tuple[int, ...] = ()
    ligand_supplied_to_canonical_atom: tuple[int, ...] = ()


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("RAW_INPUT_PROTOCOL_JSON_MUST_BE_OBJECT")
    return value


def resolve_input_protocol(
    protocol_json: Path | None,
    *,
    esm_model_sha256: str,
    strict_versions: bool = False,
) -> ResolvedInputProtocol:
    """Resolve inference-sensitive production parameters from PT/release metadata.

    ``protocol_json`` may be a PT ``root_manifest.json`` or a compact release
    object containing ``canonical_conformer``, ``protein_esm_input`` and
    optionally torsion/protein-geometry/software metadata. No server path from
    the manifest is consumed.
    """

    runtime = runtime_versions()
    warnings: list[str] = []
    if protocol_json is None:
        conformer = CanonicalConformerProtocol()
        return ResolvedInputProtocol(
            conformer_protocol=conformer,
            esm_protocol={},
            report={
                "source": "code_defaults",
                "strict_pt_equivalence": False,
                "warnings": [
                    "NO_RELEASE_INPUT_PROTOCOL_PROVIDED; code defaults are used and strict PT equivalence is not claimed"
                ],
                "runtime_versions": runtime,
                "canonical_conformer": conformer.payload(),
            },
        )

    path = Path(protocol_json).expanduser().resolve()
    obj = _read_json(path)
    bundle = obj.get("root_protocol_bundle", obj.get("protocol_bundle", obj))
    if not isinstance(bundle, dict):
        raise ValueError("RAW_INPUT_PROTOCOL_BUNDLE_INVALID")
    canonical = bundle.get("canonical_conformer")
    if not isinstance(canonical, dict):
        raise ValueError("RAW_INPUT_PROTOCOL_MISSING_CANONICAL_CONFORMER")
    conformer = CanonicalConformerProtocol(**canonical)

    esm = bundle.get("protein_esm_input", obj.get("protein_esm_input", {}))
    if not isinstance(esm, dict):
        raise ValueError("RAW_INPUT_PROTOCOL_ESM_INVALID")
    expected_esm = str(esm.get("model_sha256", obj.get("esm_model_sha256", ""))).strip()
    if expected_esm and expected_esm != str(esm_model_sha256):
        raise ValueError(
            f"RAW_INPUT_ESM_MODEL_SHA256_MISMATCH:expected={expected_esm}:actual={esm_model_sha256}"
        )
    if esm.get("output_dtype") not in (None, "", "fp16"):
        raise ValueError("RAW_INPUT_ESM_OUTPUT_DTYPE_UNSUPPORTED_BY_CURRENT_BUILDER")
    if esm.get("backend") not in (None, "", "esm2"):
        raise ValueError("RAW_INPUT_ESM_BACKEND_UNSUPPORTED")

    torsion = bundle.get("torsion")
    if torsion:
        current = resolve_torsion_v2_protocol()
        if not isinstance(torsion, dict):
            raise ValueError("RAW_INPUT_TORSION_PROTOCOL_INVALID")
        expected_signature = str(torsion.get("protocol_signature", ""))
        if expected_signature and expected_signature != current.signature():
            raise ValueError("RAW_INPUT_TORSION_PROTOCOL_MISMATCH")
        expected_payload = torsion.get("protocol")
        if expected_payload not in (None, {}) and expected_payload != current.payload():
            raise ValueError("RAW_INPUT_TORSION_PROTOCOL_PAYLOAD_MISMATCH")
    expected_geometry = bundle.get("protein_geometry_input")
    if expected_geometry not in (None, "", PROTEIN_GEOMETRY_INPUT_PROTOCOL):
        raise ValueError("RAW_INPUT_PROTEIN_GEOMETRY_PROTOCOL_MISMATCH")
    expected_chemistry = bundle.get("ligand_static_chemistry")
    if expected_chemistry not in (None, "", LIGAND_STATIC_CHEMISTRY_PROTOCOL):
        raise ValueError("RAW_INPUT_LIGAND_STATIC_CHEMISTRY_PROTOCOL_MISMATCH")

    software = obj.get("root_software_versions", obj.get("software_versions", {}))
    if isinstance(software, dict):
        expected_rdkit = str(software.get("rdkit", "")).strip()
        actual_rdkit = str(runtime.get("rdkit", rdBase.rdkitVersion))
        if expected_rdkit and expected_rdkit != actual_rdkit:
            message = f"RDKIT_VERSION_DIFFERS:expected={expected_rdkit}:actual={actual_rdkit}"
            if strict_versions:
                raise ValueError(f"RAW_INPUT_{message}")
            warnings.append(message)

    report = {
        "source": str(path),
        "strict_pt_equivalence": False,
        "equivalence_note": "Parameters were resolved; tensor/output equivalence requires a separate raw/PT comparison.",
        "strict_versions_requested": bool(strict_versions),
        "warnings": warnings,
        "runtime_versions": runtime,
        "canonical_conformer": conformer.payload(),
        "protein_esm_input": dict(esm),
    }
    return ResolvedInputProtocol(conformer, dict(esm), report)


def _materialize_structure(path: Path, work: Path) -> tuple[Path, str]:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        if len(suffixes) < 2 or suffixes[-2] not in {".pdb", ".cif", ".mmcif"}:
            raise ValueError("UNSUPPORTED_COMPRESSED_PROTEIN_FORMAT")
        target = work / ("source_uncompressed" + suffixes[-2])
        with gzip.open(path, "rb") as src, target.open("wb") as dst:
            dst.write(src.read())
        return target, "".join(suffixes[-2:])
    if path.suffix.lower() not in {".pdb", ".cif", ".mmcif"}:
        raise ValueError("UNSUPPORTED_PROTEIN_FORMAT")
    return path, path.suffix.lower()


def _protein_like_resname(name: str) -> bool:
    value = str(name).strip().upper()
    return value in AA20 or value in RESNAME_MAP


def _icode(seqid: gemmi.SeqId) -> str:
    value = str(seqid.icode).strip()
    return "_" if value in {"", " ", ".", "?"} else value


def _selector_values(model: gemmi.Model, namespace: str) -> list[str]:
    values: list[str] = []
    seen: set[str] = set()
    if namespace == "auth":
        for chain in model:
            value = str(chain.name)
            if value in seen:
                raise ValueError(f"DUPLICATE_RECEPTOR_AUTH_CHAIN_ID:{value}")
            seen.add(value)
            values.append(value)
        return values
    if namespace != "label":
        raise ValueError("CHAIN_NAMESPACE_MUST_BE_AUTH_OR_LABEL")
    for chain in model:
        for residue in chain:
            value = str(residue.subchain).strip()
            if not value:
                raise ValueError("LABEL_CHAIN_SELECTION_REQUIRES_MMCIF_LABEL_ASYM_ID")
            if value not in seen:
                seen.add(value)
                values.append(value)
    return values


def _select_structure(
    structure: gemmi.Structure,
    work: Path,
    *,
    model_index: int,
    chains: Sequence[str] | None,
    chain_namespace: str,
) -> tuple[Path, dict[str, str], dict[str, str], dict[str, object], dict[str, object]]:
    if not 0 <= int(model_index) < len(structure):
        raise ValueError(
            f"RECEPTOR_MODEL_INDEX_OUT_OF_RANGE:index={model_index}:model_count={len(structure)}"
        )
    source_model = structure[int(model_index)]
    available = _selector_values(source_model, chain_namespace)
    requested = list(dict.fromkeys(str(v) for v in (chains or available)))
    missing = [value for value in requested if value not in set(available)]
    if missing:
        raise ValueError(f"REQUESTED_RECEPTOR_CHAIN_NOT_FOUND:{missing}")
    if not requested:
        raise ValueError("RECEPTOR_CHAIN_SELECTION_EMPTY")

    selected = gemmi.Structure()
    selected.name = structure.name
    out_model = gemmi.Model("1")
    kept_selector: list[str] = []
    selector_auth: dict[str, set[str]] = {value: set() for value in requested}
    removed_by_resname: dict[str, int] = {}
    removed_residue_count = 0
    for chain in source_model:
        out_chain = gemmi.Chain(chain.name)
        for residue in chain:
            selector = chain.name if chain_namespace == "auth" else str(residue.subchain).strip()
            if selector not in requested:
                continue
            if selector not in kept_selector:
                kept_selector.append(selector)
            selector_auth.setdefault(selector, set()).add(str(chain.name))
            out_chain.add_residue(residue.clone())
            if not _protein_like_resname(residue.name):
                name = str(residue.name).strip().upper() or "<blank>"
                removed_by_resname[name] = removed_by_resname.get(name, 0) + 1
                removed_residue_count += 1
        if len(out_chain):
            out_model.add_chain(out_chain)
    if set(kept_selector) != set(requested):
        raise ValueError("RECEPTOR_CHAIN_SELECTION_DROPPED_REQUESTED_CHAIN")
    selected.add_model(out_model)
    selected_path = work / "selected_receptor.cif"
    selected.make_mmcif_document().write_file(str(selected_path))

    alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits
    if len(requested) > len(alphabet):
        raise ValueError("RECEPTOR_EXCEEDS_PDB_INTERMEDIATE_CHAIN_CAPACITY")
    # Preserve source encounter order when the user did not reorder chains; this
    # matches the previous normalized-input path and AIDocking PDB expectations.
    ordered = [value for value in available if value in set(requested)]
    rename = {value: alphabet[index] for index, value in enumerate(ordered)}
    ambiguous_auth = {key: sorted(values) for key, values in selector_auth.items() if key in ordered and len(values) != 1}
    if ambiguous_auth:
        raise ValueError(f"RECEPTOR_SELECTED_CHAIN_HAS_AMBIGUOUS_AUTH_MAPPING:{ambiguous_auth}")
    normalized_to_selector = {rename[value]: value for value in ordered}
    normalized_to_auth = {rename[value]: next(iter(selector_auth[value])) for value in ordered}
    # Output mmCIF restores the source author-chain namespace. The explicit
    # selection namespace remains recorded separately so label_asym selection is
    # traceable rather than silently becoming an output chain rename.
    inverse = normalized_to_auth
    selection_report = {
        "model_index_zero_based": int(model_index),
        "model_number": int(source_model.num),
        "model_count": len(structure),
        "chain_namespace": chain_namespace,
        "available_chains": available,
        "selected_chains": ordered,
        "selected_chain_auth_ids": {
            key: sorted(selector_auth.get(key, set())) for key in ordered
        },
        "normalized_to_selected_chain": normalized_to_selector,
        "normalized_to_auth_chain": normalized_to_auth,
        "default_scope": "all selected-model chains" if chains is None else "explicit user chain selection",
        "assembly_expansion": "not_performed; provide the desired assembled structure explicitly",
    }
    removed_report = {
        "removed_nonprotein_residue_count_before_normalization": int(removed_residue_count),
        "removed_nonprotein_residue_resname_counts": dict(sorted(removed_by_resname.items())),
    }
    return selected_path, rename, inverse, selection_report, removed_report


def _source_atom_inventory(
    structure: gemmi.Structure,
    *,
    model_index: int,
    selected: set[str],
    chain_namespace: str,
    rename: Mapping[str, str],
) -> tuple[dict[tuple[str, str, str], dict], dict[int, dict]]:
    by_partner: dict[tuple[str, str, str], dict] = {}
    by_serial: dict[int, dict] = {}
    model = structure[int(model_index)]
    for chain in model:
        for residue in chain:
            selector = chain.name if chain_namespace == "auth" else str(residue.subchain).strip()
            if selector not in selected:
                continue
            protein = _protein_like_resname(residue.name)
            for atom in residue:
                rec = {
                    "protein": protein,
                    "is_hydrogen": atom.element.name.upper() in {"H", "D"},
                    "resname": str(residue.name).strip().upper(),
                    "selector": selector,
                    "auth_chain": str(chain.name),
                    "seqid": str(residue.seqid),
                    "resseq": int(residue.seqid.num),
                    "icode": _icode(residue.seqid),
                    "atom_name": str(atom.name).strip(),
                    "normalized_key": (
                        rename[selector], int(residue.seqid.num), _icode(residue.seqid), str(atom.name).strip()
                    ),
                    "xyz": np.asarray([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64),
                }
                by_partner[(str(chain.name), str(residue.seqid), str(atom.name).strip())] = rec
                if int(atom.serial) > 0:
                    by_serial[int(atom.serial)] = rec
    return by_partner, by_serial


def _collect_explicit_connection_expectations(
    structure: gemmi.Structure,
    *,
    model_index: int,
    selected: set[str],
    chain_namespace: str,
    rename: Mapping[str, str],
) -> tuple[list[dict[str, object]], list[str]]:
    """Collect protein-protein explicit bonds without injecting raw-only edges.

    The production PT artifact strips LINK/SSBOND/CONECT during protein
    normalization. For parity, raw inference therefore asks the existing
    production topology builder to reconstruct the bond. A selected protein
    crosslink that production cannot represent is rejected instead of silently
    dropped or unilaterally added only at inference time.
    """

    by_partner, by_serial = _source_atom_inventory(
        structure, model_index=model_index, selected=selected,
        chain_namespace=chain_namespace, rename=rename,
    )
    expectations: dict[tuple[tuple, tuple], dict[str, object]] = {}
    warnings: list[str] = []

    def add_pair(a: dict, b: dict, source: str) -> None:
        if not (a["protein"] and b["protein"]):
            return
        if a["is_hydrogen"] or b["is_hydrogen"]:
            return  # Explicit hydrogens are outside the shared heavy-atom input.
        pair = tuple(sorted((tuple(a["normalized_key"]), tuple(b["normalized_key"]))))
        expectations.setdefault(pair, {"a": pair[0], "b": pair[1], "source": source})

    for connection in structure.connections:
        if connection.type not in (gemmi.ConnectionType.Covale, gemmi.ConnectionType.Disulf):
            continue
        partners = []
        for partner in (connection.partner1, connection.partner2):
            partners.append(by_partner.get((
                str(partner.chain_name), str(partner.res_id.seqid), str(partner.atom_name).strip()
            )))
        present = [p for p in partners if p is not None]
        if len(present) == 2:
            if present[0]["protein"] and present[1]["protein"]:
                if connection.asu == gemmi.Asu.Different:
                    raise ValueError("SYMMETRY_PROTEIN_COVALENT_CONNECTION_UNSUPPORTED")
                add_pair(present[0], present[1], f"gemmi_{connection.type.name.lower()}")
            elif bool(present[0]["protein"]) != bool(present[1]["protein"]):
                raise ValueError("COVALENT_CONNECTION_TO_REMOVED_NONPROTEIN_COMPONENT_UNSUPPORTED")
        elif len(present) == 1 and present[0]["protein"]:
            raise ValueError("COVALENT_CONNECTION_TO_UNSELECTED_OR_REMOVED_COMPONENT_UNSUPPORTED")

    seen_conect: set[tuple[int, int]] = set()
    for first, neighbors in structure.conect_map.items():
        for second in neighbors:
            edge = tuple(sorted((int(first), int(second))))
            if edge in seen_conect:
                continue
            seen_conect.add(edge)
            a, b = by_serial.get(edge[0]), by_serial.get(edge[1])
            if a is not None and b is not None and a["protein"] and b["protein"]:
                add_pair(a, b, "pdb_conect")
            elif (a is not None and a["protein"]) or (b is not None and b["protein"]):
                warnings.append(
                    "AMBIGUOUS_CONECT_TO_REMOVED_NONPROTEIN_COMPONENT_IGNORED; metal coordination is not promoted to a protein covalent edge"
                )
    return list(expectations.values()), list(dict.fromkeys(warnings))


def _validate_explicit_connections(atom_payload: Mapping[str, object], expectations: Sequence[Mapping[str, object]]) -> dict:
    keys = {
        (str(c), int(r), str(i).strip() or "_", str(a).strip()): idx
        for idx, (c, r, i, a) in enumerate(zip(
            atom_payload["prot_atom_chain"], atom_payload["prot_atom_resseq"],
            atom_payload["prot_atom_icode"], atom_payload["prot_atom_name"],
        ))
    }
    bond_index = np.asarray(atom_payload["prot_atom_bond_index"], dtype=np.int64)
    bonds = {tuple(sorted((int(a), int(b)))) for a, b in bond_index.T.tolist()}
    checked, missing_atom = 0, 0
    for row in expectations:
        ka, kb = tuple(row["a"]), tuple(row["b"])
        if ka not in keys or kb not in keys:
            raise ValueError(
                "RAW_EXPLICIT_CONNECTION_HEAVY_ATOM_REMOVED_BY_NORMALIZATION:"
                f"source={row['source']}:a={ka}:b={kb}"
            )
        checked += 1
        if tuple(sorted((keys[ka], keys[kb]))) not in bonds:
            raise ValueError(
                "RAW_EXPLICIT_PROTEIN_CONNECTION_NOT_REPRESENTED_BY_PRODUCTION_TOPOLOGY:"
                f"source={row['source']}:a={ka}:b={kb}"
            )
    return {
        "policy": "do_not_inject_raw_only_connections; require production topology to reproduce selected protein-protein explicit bonds",
        "explicit_protein_pair_count": len(expectations),
        "checked_pair_count": checked,
        "pair_with_removed_or_unselected_altloc_atom_count": missing_atom,
    }


def _normalized_residue_original_names(pdb: Path) -> dict[tuple[str, int, str], str]:
    result: dict[tuple[str, int, str], str] = {}
    for line in Path(pdb).read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM") or len(line) < 27:
            continue
        try:
            key = (
                line[21].strip() or "_",
                int(line[22:26]),
                line[26].strip() or "_",
            )
        except ValueError:
            continue
        result.setdefault(key, line[17:20].strip().upper())
    return result


def _compose_ligand_mapping(topology_identity, admitted_identity) -> tuple[tuple[int, ...], tuple[int, ...]]:
    heavy_to_supplied = tuple(int(x) for x in admitted_identity.artifact_to_source_atom)
    canonical_to_heavy = tuple(int(x) for x in topology_identity.canonical_to_source)
    canonical_to_supplied = tuple(heavy_to_supplied[index] for index in canonical_to_heavy)
    supplied_count = int(admitted_identity.graph_identity.source_atom_count)
    supplied_to_canonical = [-1] * supplied_count
    for canonical, supplied in enumerate(canonical_to_supplied):
        supplied_to_canonical[supplied] = canonical
    return canonical_to_supplied, tuple(supplied_to_canonical)


def prepare_raw_input(
    protein: Path,
    work: Path,
    *,
    ligand_sdf: Path | None = None,
    smiles: str | None = None,
    esm_embedder,
    esm_model_sha256: str,
    conformer_protocol=None,
    model_index: int = 0,
    chains: Sequence[str] | None = None,
    chain_namespace: str = "auth",
    protocol_report: Mapping[str, object] | None = None,
    prepared_seed=None,
) -> RawInput:
    """Prepare target-free INPUT from one explicitly selected receptor scope.

    ``model_index`` is a zero-based coordinate-model index, not a PDB MODEL
    serial. ``chain_namespace='auth'`` selects author-chain IDs (PDB chain IDs);
    ``'label'`` selects mmCIF label_asym/subchain IDs. No holo-informed chain or
    pocket selection, assembly expansion, atom completion, protonation or
    minimization is performed.
    """

    if (ligand_sdf is None) == (smiles is None):
        raise ValueError("SUPPLY_EXACTLY_ONE_LIGAND_SDF_OR_SMILES")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    materialized, source_format = _materialize_structure(Path(protein), work)
    structure = gemmi.read_structure(str(materialized))
    if len(structure) < 1:
        raise ValueError("RECEPTOR_HAS_NO_COORDINATE_MODEL")
    selected_path, rename, inverse, selection_report, removed_report = _select_structure(
        structure, work, model_index=model_index, chains=chains, chain_namespace=chain_namespace,
    )
    expectations, connection_warnings = _collect_explicit_connection_expectations(
        structure, model_index=model_index, selected=set(selection_report["selected_chains"]),
        chain_namespace=chain_namespace, rename=rename,
    )

    apo = work / "receptor_normalized.pdb"
    normalization = _pdb_component(
        selected_path, apo, rename, label_mode=(chain_namespace == "label")
    )
    original_resnames = _normalized_residue_original_names(apo)

    if ligand_sdf is not None:
        admitted_mol, admitted_identity = read_admitted_ligand_identity(Path(ligand_sdf))
        ligand_source = "strict_single_record_sdf"
    else:
        parsed = Chem.MolFromSmiles(str(smiles))
        if parsed is None:
            raise ValueError("INVALID_LIGAND_SMILES")
        admitted_mol, admitted_identity = heavy_identity_in_source_order(parsed)
        if int(admitted_identity.graph_identity.fragment_count) != 1:
            raise ValueError("MULTI_FRAGMENT_LIGAND_REQUIRES_EXPLICIT_V2_COMPONENT_POLICY")
        admitted_mol.RemoveAllConformers()
        ligand_source = "smiles_rdkit_identity"
    identity = work / "ligand_identity.sdf"
    _write_identity_sdf(
        admitted_mol, identity, expected_identity=admitted_identity
    )

    protocol = conformer_protocol or CanonicalConformerProtocol()
    graph, torsion, seed_mol, topology = _input_graph(
        apo_pdb=apo,
        identity_sdf=identity,
        conformer_protocol=protocol,
        anchor_config=AnchorConfig(),
        prepared_seed=prepared_seed,
    )
    atoms, flex, esm = _build_apo_only_protein_inputs(
        stage=work,
        input_graph=graph,
        apo_pdb=apo,
        complex_id="raw_input",
        esm_embedder=esm_embedder,
        esm_model_sha256=esm_model_sha256,
        esm_output_dtype="fp16",
    )
    connection_report = _validate_explicit_connections(atoms, expectations)
    for key in ("protein_residue_order_uid", "protein_atom_order_uid"):
        graph[key] = atoms[key]
    chemistry = build_ligand_static_chemistry(
        seed_mol,
        ligand_identity_uid=topology.identity.identity_uid,
        ligand_atom_order_uid=topology.identity.atom_order_uid,
    )
    artifacts = {
        k: _to_torch_safe(v)
        for k, v in {
            "input_graph": graph,
            "torsion_v2_topology": torsion,
            "ligand_static_chemistry_input": chemistry,
            "protein_atom_input": atoms,
            "protein_flex_topology_input": flex,
            "protein_esm_input": esm,
        }.items()
    }
    inputs = dict(artifacts["input_graph"])
    for owner in (
        "ligand_static_chemistry_input",
        "protein_atom_input",
        "protein_flex_topology_input",
        "protein_esm_input",
    ):
        _merge_input_payload(inputs, artifacts[owner], owner=owner)
    sample = StrictPTV2Sample(
        complex_id="raw_input",
        inputs=inputs,
        targets=None,
        artifacts=artifacts,
        meta={"sample_uid": "raw_input"},
        qc={},
        opened_artifacts=(),
    )

    canonical_to_supplied, supplied_to_canonical = _compose_ligand_mapping(
        topology.identity, admitted_identity
    )
    warnings = list(connection_warnings)
    if str(admitted_identity.graph_identity.stereo_status) == "UNSPECIFIED_PRESENT":
        warnings.append(
            "LIGAND_HAS_UNSPECIFIED_STEREOCHEMISTRY; chemistry is preserved as supplied and no stereoisomer is guessed"
        )
    report = {
        "protein": str(Path(protein).expanduser().resolve()),
        "protein_source_format": source_format,
        "ligand_sdf": str(Path(ligand_sdf).expanduser().resolve()) if ligand_sdf else None,
        "smiles": smiles,
        "ligand_source": ligand_source,
        "ligand_identity_uid": topology.identity.identity_uid,
        "ligand_atom_order_uid": topology.identity.atom_order_uid,
        "ligand_stereo_status": admitted_identity.graph_identity.stereo_status,
        "ligand_supplied_atom_count": int(admitted_identity.graph_identity.source_atom_count),
        "ligand_canonical_to_supplied_atom": list(canonical_to_supplied),
        "ligand_supplied_to_canonical_atom": list(supplied_to_canonical),
        "protein_selection": selection_report,
        "protein_normalization": normalization,
        "normalized_to_original_chain": inverse,
        "removed_components": removed_report,
        "explicit_connections": connection_report,
        "warnings": list(dict.fromkeys(warnings)),
        "seed_protocol": protocol.payload(),
        "input_protocol": dict(protocol_report or {}),
        "scope": "selected observed protein coordinates; heavy target ligand; no completion or assembly expansion",
        "coordinate_semantics": "source receptor coordinate frame; ligand source coordinates discarded before seed generation",
    }
    (work / "input_preparation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    mapping = {
        "normalized_to_output_chain": inverse,
        "protein_residue_original_name": [
            {"normalized_chain": key[0], "resseq": key[1], "icode": key[2], "source_resname": value}
            for key, value in sorted(original_resnames.items())
        ],
        "ligand_atom_order": "canonical_heavy_atom_order",
        "ligand_canonical_to_supplied_atom": list(canonical_to_supplied),
        "ligand_supplied_to_canonical_atom": list(supplied_to_canonical),
        "note": "-1 in supplied_to_canonical denotes an explicit supplied hydrogen or another atom removed by the heavy-atom contract",
    }
    (work / "input_mapping.json").write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return RawInput(
        sample,
        seed_mol,
        inverse,
        report,
        original_resnames,
        canonical_to_supplied,
        supplied_to_canonical,
    )


def supplied_pocket(batch: dict, center, radius: float):
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("POCKET_RADIUS_MUST_BE_POSITIVE_FINITE")
    positions = batch["prot_res_pos"]
    center = torch.as_tensor(center, dtype=positions.dtype, device=positions.device).reshape(1, 3)
    if not torch.isfinite(center).all():
        raise ValueError("NONFINITE_POCKET_CENTER")
    mask = (positions - center).norm(dim=-1) <= radius
    if not mask.any():
        raise ValueError("SUPPLIED_POCKET_CONTAINS_NO_RESIDUES")
    return mask, center


def _prediction_structure(raw: RawInput, protein_xyz: np.ndarray) -> gemmi.Structure:
    atom = raw.sample.artifacts["protein_atom_input"]
    model = gemmi.Model("1")
    chains: dict[str, gemmi.Chain] = {}
    residues: dict[tuple[str, int, str], gemmi.Residue] = {}
    chain_order: list[str] = []
    residue_order: list[tuple[str, int, str]] = []
    for i, xyz in enumerate(protein_xyz):
        if str(atom["prot_atom_element"][i]).upper() in ("H", "D"):
            continue
        normalized_chain = str(atom["prot_atom_chain"][i])
        chain_id = raw.normalized_to_original_chain[normalized_chain]
        number = int(atom["prot_atom_resseq"][i])
        icode = str(atom["prot_atom_icode"][i]).strip()
        if icode in ("", "_", ".", "?"):
            icode = " "
        normalized_icode = "_" if icode == " " else icode
        key = (normalized_chain, number, icode)
        if chain_id not in chains:
            chains[chain_id] = gemmi.Chain(chain_id)
            chain_order.append(chain_id)
        if key not in residues:
            residue = gemmi.Residue()
            residue.name = raw.normalized_residue_original_name.get(
                (normalized_chain, number, normalized_icode),
                str(atom["prot_atom_resname"][i]),
            )
            residue.seqid = gemmi.SeqId(number, icode)
            residue.het_flag = "A"
            if raw.report.get("protein_selection", {}).get("chain_namespace") == "label":
                residue.subchain = str(
                    raw.report["protein_selection"].get("normalized_to_selected_chain", {}).get(
                        normalized_chain, ""
                    )
                )
            residues[key] = residue
            residue_order.append(key)
        a = gemmi.Atom()
        a.name = str(atom["prot_atom_name"][i])
        a.element = gemmi.Element(str(atom["prot_atom_element"][i]))
        a.pos = gemmi.Position(*map(float, xyz))
        a.occ = 1.0
        residues[key].add_atom(a)
    for key in residue_order:
        normalized_chain = key[0]
        output_chain = raw.normalized_to_original_chain[normalized_chain]
        chains[output_chain].add_residue(residues[key])
    for chain_id in chain_order:
        model.add_chain(chains[chain_id])
    structure = gemmi.Structure()
    structure.name = "multiflowdock_prediction"
    structure.add_model(model)
    structure.setup_entities()
    return structure


def _add_ligand_to_complex(
    structure: gemmi.Structure, mol: Chem.Mol, ligand_xyz: np.ndarray
) -> tuple[str, list[str]]:
    occupied = {str(chain.name) for chain in structure[0]}
    chain_id = "LIG"
    counter = 1
    while chain_id in occupied:
        chain_id = f"LIG{counter}"
        counter += 1
    chain = gemmi.Chain(chain_id)
    residue = gemmi.Residue()
    residue.name = "LIG"
    residue.seqid = gemmi.SeqId(1, " ")
    residue.het_flag = "H"
    element_counts: dict[str, int] = {}
    atom_names: list[str] = []
    for index, (rd_atom, xyz) in enumerate(zip(mol.GetAtoms(), ligand_xyz)):
        symbol = rd_atom.GetSymbol().upper()
        element_counts[symbol] = element_counts.get(symbol, 0) + 1
        atom = gemmi.Atom()
        atom.name = f"{symbol}{element_counts[symbol]}"
        atom_names.append(atom.name)
        atom.element = gemmi.Element(rd_atom.GetSymbol())
        atom.pos = gemmi.Position(*map(float, xyz))
        atom.occ = 1.0
        residue.add_atom(atom)
    chain.add_residue(residue)
    structure[0].add_chain(chain)
    structure.setup_entities()
    return chain_id, atom_names


def write_prediction(raw: RawInput, protein_xyz, ligand_xyz, directory: Path):
    """Write final modeled heavy atoms in the supplied receptor coordinate frame.

    ``protein.cif`` restores source residue names/selected chain identifiers;
    ``ligand.sdf`` remains the chemistry-authoritative canonical-heavy output;
    ``complex.cif`` is a coordinate convenience view and does not replace SDF
    bond/stereo semantics. Removed waters/cofactors/other ligands are not
    reinserted and are not represented as predicted coordinates.
    """

    def array(value):
        return value.detach().float().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)

    protein_xyz, ligand_xyz = array(protein_xyz), array(ligand_xyz)
    atom = raw.sample.artifacts["protein_atom_input"]
    if protein_xyz.shape != (len(atom["prot_atom_name"]), 3):
        raise ValueError("PROTEIN_OUTPUT_ATOM_COUNT_MISMATCH")
    if ligand_xyz.shape != (raw.seed_mol.GetNumAtoms(), 3):
        raise ValueError("LIGAND_OUTPUT_ATOM_COUNT_MISMATCH")
    if not np.isfinite(protein_xyz).all() or not np.isfinite(ligand_xyz).all():
        raise ValueError("NONFINITE_PREDICTION")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)

    structure = _prediction_structure(raw, protein_xyz)
    structure.make_mmcif_document().write_file(str(directory / "protein.cif"))

    mol = Chem.Mol(raw.seed_mol)
    mol.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, xyz in enumerate(ligand_xyz):
        conf.SetAtomPosition(i, tuple(map(float, xyz)))
    mol.AddConformer(conf)
    mol.SetProp("coordinate_frame", "supplied receptor; no output alignment")
    mol.SetProp("atom_order", "canonical_heavy_atom_order")
    with Chem.SDWriter(str(directory / "ligand.sdf")) as writer:
        writer.write(mol)

    complex_structure = _prediction_structure(raw, protein_xyz)
    ligand_chain, ligand_atom_names = _add_ligand_to_complex(complex_structure, mol, ligand_xyz)
    complex_structure.make_mmcif_document().write_file(str(directory / "complex.cif"))
    manifest = {
        "coordinate_frame": "supplied receptor coordinate frame",
        "protein": "protein.cif",
        "ligand_chemistry_authority": "ligand.sdf",
        "ligand_atom_order": "canonical_heavy_atom_order",
        "ligand_canonical_to_supplied_atom": list(raw.ligand_canonical_to_supplied_atom),
        "ligand_supplied_to_canonical_atom": list(raw.ligand_supplied_to_canonical_atom),
        "complex_coordinate_view": "complex.cif",
        "complex_ligand_chain": ligand_chain,
        "complex_ligand_atom_name_to_canonical_index": {
            name: index for index, name in enumerate(ligand_atom_names)
        },
        "complex_cif_chemistry_note": "ligand bond order/stereochemistry authority remains ligand.sdf",
        "omitted_components": "input hydrogens, waters, ions, cofactors and other ligands removed by input preparation are not reinserted",
        "protein_scope": raw.report.get("protein_selection", {}),
    }
    (directory / "output_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
