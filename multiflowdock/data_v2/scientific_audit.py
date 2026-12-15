from __future__ import annotations

import json
import math
import os
import platform
import shutil
import statistics
import sys
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from multiflowdock.data_v2_candidate.identity import sha256_file
from multiflowdock.data_v2_candidate.selection import load_fixed_sample_manifest
from multiflowdock.coflowdock.apo2mol import read_residue_atom_table
from multiflowdock.geometry.protein_chi_torch import apply_protein_chi_delta
from multiflowdock.geometry.so3_torch import axis_angle_to_matrix

from .contracts import BuildProfile, PT_V2_CONTRACT
from .collate import collate_strict_pt_v2
from .loader import StrictPTV2Loader, adapt_strict_pt_v2_for_frozen_trunk
from .pt_schema_v2 import _dihedral_rad


SCIENTIFIC_AUDIT_CONTRACT = "coflowdock-pt-v2-scientific-audit-v3-coordinate-closure"


def reuse_verified_scientific_evidence(
    source_dir: Path, output_dir: Path, *, root_manifest: Path, expected_sample_n: int,
) -> dict[str, Any]:
    """Reuse a completed audit on the identical root; never infer PASS from logs."""
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    hashes = json.loads((source_dir / "evidence_hashes.json").read_text(encoding="utf-8"))
    expected_files = {"run_config.json", "summary.json", "sample_audit.jsonl", "sample_audit.tsv"}
    if (
        hashes.get("contract_version") != SCIENTIFIC_AUDIT_CONTRACT
        or hashes.get("input", {}).get("pt_root_manifest_sha256") != sha256_file(root_manifest)
        or set(hashes.get("outputs", {})) != expected_files
    ):
        raise ValueError("SCIENTIFIC_REUSE_CONTRACT_OR_ROOT_MISMATCH")
    for name, digest in hashes["outputs"].items():
        if sha256_file(source_dir / name) != digest:
            raise ValueError(f"SCIENTIFIC_REUSE_OUTPUT_HASH_MISMATCH:{name}")
    summary = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((source_dir / "run_config.json").read_text(encoding="utf-8"))
    if (
        summary.get("status") != "PASS"
        or summary.get("contract_version") != SCIENTIFIC_AUDIT_CONTRACT
        or summary.get("sample_n") != expected_sample_n
        or summary.get("contract_ok_n") != expected_sample_n
        or summary.get("contract_bad_n") != 0
        or config.get("pt_root_manifest_sha256") != sha256_file(root_manifest)
        or config.get("selected_sample_n") != expected_sample_n
        or config.get("limit") != 0
        or config.get("fixed_sample_manifest_sha256")
    ):
        raise ValueError("SCIENTIFIC_REUSE_NOT_COMPLETE_PASS")
    output_dir.mkdir(parents=True, exist_ok=False)
    for name in sorted(expected_files | {"evidence_hashes.json"}):
        shutil.copy2(source_dir / name, output_dir / name)
    return {"source_dir": str(source_dir), "status": "VERIFIED_REUSED_NOT_RERUN",
            "evidence_hashes_sha256": sha256_file(source_dir / "evidence_hashes.json")}


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _write_json(path: Path, payload: Any) -> None:
    _atomic_write(
        path,
        (
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        ).encode("utf-8"),
    )


def _tensor(
    value: Any,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if torch.is_tensor(value):
        out = value.detach().cpu()
    else:
        out = torch.as_tensor(value)
    return out.to(dtype=dtype) if dtype is not None else out


def _vector(
    graph: Mapping[str, Any],
    key: str,
    n: int,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    if key not in graph:
        raise KeyError(f"SCIENTIFIC_AUDIT_FIELD_MISSING:{key}")
    value = _tensor(graph[key], dtype=dtype).reshape(-1)
    if int(value.numel()) != int(n):
        raise ValueError(
            f"SCIENTIFIC_AUDIT_VECTOR_SHAPE:{key}:"
            f"actual={tuple(value.shape)}:expected=({n},)"
        )
    return value


def _matrix(
    graph: Mapping[str, Any],
    key: str,
    n: int,
    d: int,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    if key not in graph:
        raise KeyError(f"SCIENTIFIC_AUDIT_FIELD_MISSING:{key}")
    value = _tensor(graph[key], dtype=dtype)
    if tuple(value.shape) != (int(n), int(d)):
        raise ValueError(
            f"SCIENTIFIC_AUDIT_MATRIX_SHAPE:{key}:"
            f"actual={tuple(value.shape)}:expected=({n},{d})"
        )
    return value


def _finite(value: torch.Tensor, *, key: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"SCIENTIFIC_AUDIT_NONFINITE:{key}")


def _rmsd(left: torch.Tensor, right: torch.Tensor) -> float | None:
    if left.shape != right.shape or left.ndim != 2 or left.shape[-1] != 3:
        raise ValueError(
            f"RMSD_SHAPE_MISMATCH:left={tuple(left.shape)}:right={tuple(right.shape)}"
        )
    if int(left.shape[0]) == 0:
        return None
    return float(
        torch.sqrt(torch.mean(torch.sum((left - right) ** 2, dim=-1))).item()
    )


def _max_atom_error(left: torch.Tensor, right: torch.Tensor) -> float | None:
    if int(left.shape[0]) == 0:
        return None
    return float(torch.linalg.norm(left - right, dim=-1).max().item())


def chi_angle_replay_error(
    apo: torch.Tensor, delta: torch.Tensor, target: torch.Tensor, period: torch.Tensor
) -> torch.Tensor:
    """Angular closure in the declared per-chi quotient space (pi or 2*pi)."""
    if apo.ndim != 1 or not (apo.shape == delta.shape == target.shape == period.shape):
        raise ValueError("SCIENTIFIC_AUDIT_CHI_REPLAY_SHAPE")
    for key, value in (("apo", apo), ("delta", delta), ("target", target), ("period", period)):
        _finite(value, key=f"chi_{key}")
    if bool((period <= 0).any()):
        raise ValueError("SCIENTIFIC_AUDIT_CHI_PERIOD_NONPOSITIVE")
    return ((apo + delta - target + period / 2) % period - period / 2).abs()


def _chi_ptr(group_cid: torch.Tensor, n_chi: int) -> torch.Tensor:
    group_cid = group_cid.to(dtype=torch.long).reshape(-1)
    if bool(((group_cid < 0) | (group_cid >= n_chi)).any()):
        raise ValueError("CHI_GROUP_CID_OUT_OF_RANGE")
    if int(group_cid.numel()) and bool((group_cid[1:] < group_cid[:-1]).any()):
        raise ValueError("CHI_GROUP_CID_NOT_MONOTONIC")
    counts = torch.bincount(group_cid, minlength=n_chi)
    return torch.cat(
        [torch.zeros((1,), dtype=torch.long), counts.cumsum(dim=0)], dim=0
    )


def chi_coordinate_replay_error(
    positions: torch.Tensor, quads: torch.Tensor, target: torch.Tensor,
    period: torch.Tensor, valid: torch.Tensor,
) -> torch.Tensor:
    """Measure actual replay coordinates in the SAME convention as PT targets.

    Arithmetic closure of apo_angle + delta is insufficient: it cannot detect
    the wrong sign at the dihedral-to-Rodrigues boundary or a silent no-op.
    """
    if quads.shape != (target.numel(), 4) or not (
        target.ndim == 1 and target.shape == period.shape == valid.shape
    ):
        raise ValueError("SCIENTIFIC_AUDIT_CHI_COORDINATE_SHAPE")
    if bool(((quads < 0) | (quads >= positions.shape[0])).any()):
        raise ValueError("SCIENTIFIC_AUDIT_CHI_QUAD_OUT_OF_RANGE")
    selected = valid.bool()
    xyz = _tensor(positions, dtype=torch.float64).numpy()
    measured = torch.tensor(
        [_dihedral_rad(xyz[q]) for q in quads[selected].tolist()],
        dtype=torch.float64,
    )
    return chi_angle_replay_error(
        measured, torch.zeros_like(measured), target[selected], period[selected],
    )


def protein_mapping_frame_checks(
    *, residue_pos: torch.Tensor, frame_origin: torch.Tensor,
    input_frame_valid: torch.Tensor, common_res: torch.Tensor,
    atom_res_index: torch.Tensor, atom_target_valid: torch.Tensor,
) -> dict[str, bool]:
    # Invalid N/CA/C frames have masked placeholder origins, not graph CA/centroid
    # positions. Conversely a mapped residue may have valid atom labels despite
    # lacking a complete frame. Mapping and frame availability are distinct.
    return {
        "input_frame_origins_match": torch.allclose(
            residue_pos[input_frame_valid], frame_origin[input_frame_valid],
            atol=1e-5, rtol=0.0,
        ),
        "atom_target_subset_of_mapped": not bool(
            (atom_target_valid & ~common_res[atom_res_index]).any()
        ),
    }


def replay_protein_frame_and_chi(
    *,
    atom_pos_apo: torch.Tensor,
    atom_res_index: torch.Tensor,
    apo_res_pos: torch.Tensor,
    target_res_translation: torch.Tensor,
    target_res_rotation: torch.Tensor,
    frame_valid_mask: torch.Tensor,
    chi_delta: torch.Tensor,
    chi_axis_bonds: torch.Tensor,
    chi_group_index: torch.Tensor,
    chi_group_cid: torch.Tensor,
    chi_valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replay PT dihedral deltas, not raw right-handed rotation angles.

    pt_schema_v2._dihedral_rad decreases under a positive right-handed rotation
    around quad[1] -> quad[2]. Thus PT delta -> Rodrigues angle is -delta.
    This conversion does NOT change stored PT angles or the legacy integrator.
    """

    atom_pos_apo = _tensor(atom_pos_apo, dtype=torch.float64).reshape(-1, 3)
    atom_res_index = _tensor(atom_res_index, dtype=torch.long).reshape(-1)
    apo_res_pos = _tensor(apo_res_pos, dtype=torch.float64).reshape(-1, 3)
    target_res_translation = _tensor(
        target_res_translation, dtype=torch.float64
    ).reshape(-1, 3)
    target_res_rotation = _tensor(
        target_res_rotation, dtype=torch.float64
    ).reshape(-1, 3)
    frame_valid_mask = _tensor(frame_valid_mask).reshape(-1).bool()
    n_res = int(apo_res_pos.shape[0])
    if (
        target_res_translation.shape != apo_res_pos.shape
        or target_res_rotation.shape != apo_res_pos.shape
        or int(frame_valid_mask.numel()) != n_res
        or int(atom_res_index.numel()) != int(atom_pos_apo.shape[0])
    ):
        raise ValueError("PROTEIN_FRAME_REPLAY_SHAPE_MISMATCH")
    if bool(((atom_res_index < 0) | (atom_res_index >= n_res)).any()):
        raise ValueError("PROTEIN_ATOM_RES_INDEX_OUT_OF_RANGE")

    frame_xyz = atom_pos_apo.clone()
    rotation = axis_angle_to_matrix(target_res_rotation)
    for residue_index in range(n_res):
        atom_mask = atom_res_index == residue_index
        if not bool(atom_mask.any()) or not bool(frame_valid_mask[residue_index]):
            continue
        local = atom_pos_apo[atom_mask] - apo_res_pos[residue_index]
        frame_xyz[atom_mask] = (
            local @ rotation[residue_index].transpose(0, 1)
            + apo_res_pos[residue_index]
            + target_res_translation[residue_index]
        )

    chi_delta = _tensor(chi_delta, dtype=torch.float64).reshape(-1)
    n_chi = int(chi_delta.numel())
    chi_axis_bonds = _tensor(chi_axis_bonds, dtype=torch.long).reshape(-1, 2)
    chi_group_index = _tensor(chi_group_index, dtype=torch.long).reshape(-1)
    chi_group_cid = _tensor(chi_group_cid, dtype=torch.long).reshape(-1)
    chi_valid_mask = _tensor(chi_valid_mask).reshape(-1).bool()
    if (
        tuple(chi_axis_bonds.shape) != (n_chi, 2)
        or int(chi_group_index.numel()) != int(chi_group_cid.numel())
        or int(chi_valid_mask.numel()) != n_chi
    ):
        raise ValueError("PROTEIN_CHI_REPLAY_SHAPE_MISMATCH")
    if n_chi == 0:
        return frame_xyz, frame_xyz.clone()
    ptr = _chi_ptr(chi_group_cid, n_chi)
    chi_xyz = apply_protein_chi_delta(
        frame_xyz,
        -chi_delta,
        chi_axis_bonds,
        chi_group_index,
        ptr,
        chi_mask=chi_valid_mask,
    )
    return frame_xyz, chi_xyz


def _atom_key_rows(graph: Mapping[str, Any]) -> list[str]:
    names = list(graph["sidecar_prot_atom_name"])
    chains = list(graph["sidecar_prot_atom_chain"])
    resseq = _tensor(
        graph["sidecar_prot_atom_resseq"], dtype=torch.long
    ).reshape(-1)
    icodes = list(graph["sidecar_prot_atom_icode"])
    n = len(names)
    if not (len(chains) == len(icodes) == int(resseq.numel()) == n):
        raise ValueError("INPUT_PROTEIN_ATOM_IDENTITY_SHAPE_MISMATCH")
    return [
        f"{str(chains[i])}:{int(resseq[i].item())}:{str(icodes[i])}:"
        f"{str(names[i]).strip()}"
        for i in range(n)
    ]



PEPTIDE_ADJACENCY_PROTOCOL = (
    "coflowdock-pdb-numbering-ter-aware-peptide-adjacency-v1-"
    "heuristic-not-seqres-authority"
)
PEPTIDE_ADJACENT = "SEQUENCE_ADJACENT_PEPTIDE_BOND"
PEPTIDE_GAP = "SEQUENCE_GAP_NOT_A_PEPTIDE_BOND"
PEPTIDE_MISSING_ATOM = "MISSING_C_OR_N"
PEPTIDE_BOUNDARY = "CHAIN_OR_TER_BOUNDARY"


def _insertion_rank(value: Any) -> int | None:
    text = str(value).strip()
    if text in {"", "_", ".", "?"}:
        return 0
    if len(text) != 1:
        return None
    ch = text.upper()
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A") + 1
    if "0" <= ch <= "9":
        return 100 + int(ch)
    return None


def classify_residue_adjacency(
    residue_chains: Sequence[Any],
    residue_resseq: Sequence[int],
    residue_icodes: Sequence[Any],
    *,
    residue_segment_ids: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """Classify consecutive observed residues without using C-N distance.

    This is intentionally a TER-aware PDB-numbering heuristic, not a SEQRES or
    mmCIF polymer-neighbour authority.  Numbering jumps are reported as gaps
    and are never evaluated as peptide-bond fractures.
    """

    n = len(residue_chains)
    if len(residue_resseq) != n or len(residue_icodes) != n:
        raise ValueError("PEPTIDE_RESIDUE_IDENTITY_SHAPE_MISMATCH")
    if residue_segment_ids is None:
        residue_segment_ids = [0] * n
    if len(residue_segment_ids) != n:
        raise ValueError("PEPTIDE_SEGMENT_ID_SHAPE_MISMATCH")
    out: list[dict[str, Any]] = []
    for left in range(max(0, n - 1)):
        right = left + 1
        chain_left = str(residue_chains[left])
        chain_right = str(residue_chains[right])
        seg_left = str(residue_segment_ids[left])
        seg_right = str(residue_segment_ids[right])
        if chain_left != chain_right or seg_left != seg_right:
            state = PEPTIDE_BOUNDARY
        else:
            a = int(residue_resseq[left])
            b = int(residue_resseq[right])
            ia = _insertion_rank(residue_icodes[left])
            ib = _insertion_rank(residue_icodes[right])
            if a == b and ia is not None and ib is not None and ib == ia + 1:
                state = PEPTIDE_ADJACENT
            elif b == a + 1 and ib == 0:
                state = PEPTIDE_ADJACENT
            else:
                state = PEPTIDE_GAP
        out.append({"left": left, "right": right, "state": state})
    return out


def peptide_baseline_from_pdb(pdb_path: str | Path) -> dict[str, Any]:
    """Read-only peptide baseline with TER-aware numbering-gap separation."""

    path = Path(pdb_path).expanduser().resolve()
    residue_table = read_residue_atom_table(path)
    observed: list[tuple[str, int, str, int]] = []
    seen: set[tuple[str, int, str, int]] = set()
    segment = 0
    in_model = False
    last_chain = "_"
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("MODEL"):
            if in_model:
                break
            in_model = True
            continue
        if in_model and line.startswith("ENDMDL"):
            break
        if line.startswith("TER"):
            segment += 1
            continue
        if not line.startswith("ATOM") or len(line) < 27:
            continue
        chain = (line[21] or " ").strip() or "_"
        last_chain = chain
        try:
            resseq = int(line[22:26])
        except Exception:
            continue
        icode = line[26].strip() or "_"
        item = (chain, resseq, icode, segment)
        if item not in seen:
            seen.add(item)
            observed.append(item)
    base_key_counts: dict[tuple[str, int, str], int] = {}
    for chain, resseq_i, icode_i, _segment in observed:
        key = (chain, int(resseq_i), icode_i)
        base_key_counts[key] = base_key_counts.get(key, 0) + 1
    duplicate_keys = {key for key, count in base_key_counts.items() if count > 1}
    duplicate_key_n = sum(base_key_counts[key] - 1 for key in duplicate_keys)
    chains = [x[0] for x in observed]
    resseq = [x[1] for x in observed]
    icodes = [x[2] for x in observed]
    segments = [x[3] for x in observed]
    adjacency = classify_residue_adjacency(
        chains, resseq, icodes, residue_segment_ids=segments
    )
    distances: list[float] = []
    adjacent_n = 0
    gap_n = 0
    boundary_n = 0
    missing_n = 0
    for row in adjacency:
        state = row["state"]
        if state == PEPTIDE_GAP:
            gap_n += 1
            continue
        if state == PEPTIDE_BOUNDARY:
            boundary_n += 1
            continue
        adjacent_n += 1
        left = observed[int(row["left"])]
        right = observed[int(row["right"])]
        lk = left[:3]
        rk = right[:3]
        # If one residue key appears in multiple TER segments, the current
        # residue-table key is ambiguous. Report it instead of inventing a bond.
        if lk in duplicate_keys or rk in duplicate_keys or lk not in residue_table or rk not in residue_table:
            missing_n += 1
            continue
        latoms = residue_table[lk].get("atoms", {})
        ratoms = residue_table[rk].get("atoms", {})
        if "C" not in latoms or "N" not in ratoms:
            missing_n += 1
            continue
        distance = float(
            torch.linalg.norm(
                torch.as_tensor(latoms["C"], dtype=torch.float64)
                - torch.as_tensor(ratoms["N"], dtype=torch.float64)
            ).item()
        )
        if not math.isfinite(distance):
            raise ValueError("PEPTIDE_BASELINE_NONFINITE_DISTANCE")
        distances.append(distance)
    values = torch.tensor(distances, dtype=torch.float64)
    return {
        "protocol": PEPTIDE_ADJACENCY_PROTOCOL,
        "authority_status": "PDB_NUMBERING_TER_AWARE_HEURISTIC_NOT_SEQRES",
        "residue_record_n": len(observed),
        "sequence_adjacent_n": adjacent_n,
        "sequence_gap_n": gap_n,
        "chain_or_ter_boundary_n": boundary_n,
        "missing_c_or_n_n": missing_n,
        "duplicate_residue_key_across_segments_n": duplicate_key_n,
        "distance_stats": _distance_stats(values, fracture_cutoff=2.0),
    }

def _adjacent_residue_pairs(
    chains: Sequence[Any],
    resseq: Sequence[int],
    icodes: Sequence[Any],
) -> tuple[list[tuple[int, int]], int]:
    pairs: list[tuple[int, int]] = []
    skipped_numbering_gaps = 0
    for left in range(len(resseq) - 1):
        right = left + 1
        if str(chains[left]) != str(chains[right]):
            continue
        a, b = int(resseq[left]), int(resseq[right])
        ia, ib = str(icodes[left]).strip(), str(icodes[right]).strip()
        same_number_insertion = a == b and ia != ib
        next_number = b == a + 1
        if same_number_insertion or next_number:
            pairs.append((left, right))
        elif b > a:
            skipped_numbering_gaps += 1
    return pairs, skipped_numbering_gaps


def peptide_cn_distances(
    *,
    atom_keys: Sequence[str],
    atom_res_index: torch.Tensor,
    positions: torch.Tensor,
    atom_valid: torch.Tensor,
    residue_chains: Sequence[Any],
    residue_resseq: Sequence[int],
    residue_icodes: Sequence[Any],
    peptide_atom_pair_index: Any | None = None,
) -> tuple[torch.Tensor, int, int]:
    """Return C(i)-N(i+1) distances over sequence-adjacent residues."""

    atom_res_index = _tensor(atom_res_index, dtype=torch.long).reshape(-1)
    positions = _tensor(positions, dtype=torch.float64).reshape(-1, 3)
    atom_valid = _tensor(atom_valid).reshape(-1).bool()
    if not (
        len(atom_keys)
        == int(atom_res_index.numel())
        == int(positions.shape[0])
        == int(atom_valid.numel())
    ):
        raise ValueError("PEPTIDE_ATOM_ARRAY_SHAPE_MISMATCH")
    explicit_atom_pairs: list[tuple[int, int]] | None = None
    if peptide_atom_pair_index is not None:
        pair_tensor = _tensor(peptide_atom_pair_index, dtype=torch.long)
        if pair_tensor.ndim != 2 or int(pair_tensor.shape[0]) != 2:
            raise ValueError("PEPTIDE_AUTHORITY_PAIR_INDEX_SHAPE_MISMATCH")
        if pair_tensor.numel() and bool(
            ((pair_tensor < 0) | (pair_tensor >= len(atom_keys))).any()
        ):
            raise ValueError("PEPTIDE_AUTHORITY_PAIR_INDEX_OUT_OF_RANGE")
        explicit_atom_pairs = [
            (int(a), int(b)) for a, b in pair_tensor.T.tolist()
        ]
        skipped_numbering_gaps = 0
    else:
        by_res_atom: dict[tuple[int, str], int] = {}
        for atom_index, key in enumerate(atom_keys):
            atom_name = str(key).rsplit(":", 1)[-1].strip().upper()
            by_res_atom[(int(atom_res_index[atom_index].item()), atom_name)] = atom_index
        pairs, skipped_numbering_gaps = _adjacent_residue_pairs(
            residue_chains, residue_resseq, residue_icodes
        )
        explicit_atom_pairs = []
        for left, right in pairs:
            c_index = by_res_atom.get((left, "C"))
            n_index = by_res_atom.get((right, "N"))
            if c_index is not None and n_index is not None:
                explicit_atom_pairs.append((c_index, n_index))
    values: list[torch.Tensor] = []
    missing_atom_pairs = 0
    for c_index, n_index in explicit_atom_pairs:
        if not bool(atom_valid[c_index]) or not bool(atom_valid[n_index]):
            missing_atom_pairs += 1
            continue
        values.append(torch.linalg.norm(positions[c_index] - positions[n_index]))
    return (
        torch.stack(values) if values else torch.zeros((0,), dtype=torch.float64),
        missing_atom_pairs,
        skipped_numbering_gaps,
    )


def _distance_stats(values: torch.Tensor, *, fracture_cutoff: float) -> dict[str, Any]:
    values = _tensor(values, dtype=torch.float64).reshape(-1)
    _finite(values, key="peptide_cn_distance")
    if int(values.numel()) == 0:
        return {
            "evaluable_n": 0,
            "mean": None,
            "median": None,
            "max": None,
            "fracture_n": 0,
            "fracture_frac": None,
        }
    fracture_n = int((values > float(fracture_cutoff)).sum().item())
    return {
        "evaluable_n": int(values.numel()),
        "mean": float(values.mean().item()),
        "median": float(values.median().item()),
        "max": float(values.max().item()),
        "fracture_n": fracture_n,
        "fracture_frac": fracture_n / int(values.numel()),
    }


def _missing_run_stats(mask: torch.Tensor, chains: Sequence[Any]) -> dict[str, Any]:
    mask = _tensor(mask).reshape(-1).bool()
    if int(mask.numel()) != len(chains):
        raise ValueError("MISSING_RESIDUE_MASK_CHAIN_SHAPE_MISMATCH")
    lengths: list[int] = []
    current = 0
    previous_chain: str | None = None
    for index, flag in enumerate(mask.tolist()):
        chain = str(chains[index])
        if previous_chain is not None and chain != previous_chain and current:
            lengths.append(current)
            current = 0
        if flag:
            current += 1
        elif current:
            lengths.append(current)
            current = 0
        previous_chain = chain
    if current:
        lengths.append(current)
    return {
        "missing_residue_n": int(mask.sum().item()),
        "missing_residue_frac": (
            float(mask.to(torch.float64).mean().item()) if mask.numel() else None
        ),
        "missing_segment_n": len(lengths),
        "missing_segment_max_len": max(lengths, default=0),
        "missing_segment_lengths": lengths,
    }


def _reachability_metrics(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise TypeError("TORSION_V2_REACHABILITY_MAPPING_REQUIRED")
    float_keys = (
        "rigid_only_rmsd",
        "rigid_only_symmetry_rmsd",
        "target_theta_replay_rmsd",
        "target_theta_replay_symmetry_rmsd",
        "optimized_reachable_rmsd",
        "optimized_reachable_symmetry_rmsd",
        "forward_reverse_error",
        "torsion_order_error",
        "bond_length_max_abs_error",
        "bond_angle_max_abs_error_rad",
    )
    out: dict[str, Any] = {}
    for key in float_keys:
        value = float(payload.get(key, float("nan")))
        if not math.isfinite(value):
            raise ValueError(f"TORSION_REACHABILITY_NONFINITE:{key}")
        out[key] = value
    out.update(
        {
            "chirality_preserved": bool(payload.get("chirality_preserved", False)),
            "optimizer_converged": bool(payload.get("optimizer_converged", False)),
            "optimizer_nfev": int(payload.get("optimizer_nfev", 0)),
            "failure_codes": [str(x) for x in payload.get("failure_codes", [])],
            "n_torsion_actions": len(payload.get("target_delta_rad", [])),
        }
    )
    return out


def _audit_one(
    loader: StrictPTV2Loader,
    index: int,
    *,
    peptide_fracture_cutoff: float,
) -> dict[str, Any]:
    sample_dir, manifest = loader._manifest(index)
    sample = loader.load_index(index)
    return _audit_loaded(sample_dir, manifest, sample,
                         peptide_fracture_cutoff=peptide_fracture_cutoff)


def _audit_loaded(sample_dir, manifest, sample, *, peptide_fracture_cutoff):
    """Same scientific checks, accepting an already strictly loaded sample."""
    graph = adapt_strict_pt_v2_for_frozen_trunk(sample)
    failures: list[str] = []
    warnings: list[str] = []
    raw_sample_id = str(manifest["raw_sample_id"])
    try:
        lig_feat = _tensor(graph["lig_atom_feat"])
        n_lig = int(lig_feat.shape[0])
        seed = _matrix(graph, "lig_atom_pos_seed", n_lig, 3)
        crystal = _matrix(graph, "lig_atom_pos_crystal", n_lig, 3)
        projection = _matrix(graph, "lig_atom_pos_proj", n_lig, 3)
        for key, value in (
            ("lig_atom_pos_seed", seed),
            ("lig_atom_pos_crystal", crystal),
            ("lig_atom_pos_proj", projection),
        ):
            _finite(value, key=key)
        identity_ok = (
            str(graph.get("ligand_identity_uid", ""))
            == str(manifest["ligand_identity_uid"])
            == str(graph.get("target_ligand_identity_uid", ""))
        )
        atom_order_ok = (
            str(graph.get("ligand_atom_order_uid", ""))
            == str(manifest["ligand_atom_order_uid"])
            == str(graph.get("target_ligand_atom_order_uid", ""))
        )
        if not identity_ok:
            failures.append("LIGAND_IDENTITY_UID_MISMATCH")
        if not atom_order_ok:
            failures.append("LIGAND_ATOM_ORDER_UID_MISMATCH")
        reachability = _reachability_metrics(graph["torsion_v2_reachability"])
        qc_reachable = float(
            manifest.get("qc", {}).get(
                "ligand_v2_reachable_projection_rmsd", float("nan")
            )
        )
        if not math.isfinite(qc_reachable) or abs(
            qc_reachable - reachability["optimized_reachable_rmsd"]
        ) > 1e-6:
            failures.append("REACHABILITY_QC_PAYLOAD_MISMATCH")

        prot_res_pos = _tensor(graph["prot_res_pos"], dtype=torch.float64).reshape(-1, 3)
        n_res = int(prot_res_pos.shape[0])
        _finite(prot_res_pos, key="prot_res_pos")
        apo_res = _matrix(graph, "sidecar_apo_res_pos", n_res, 3)
        holo_res = _matrix(graph, "sidecar_holo_res_pos_aligned", n_res, 3)
        holo_valid = _vector(
            graph, "sidecar_holo_res_valid", n_res, dtype=torch.uint8
        ).bool()
        frame_topology_valid = _vector(
            graph, "sidecar_res_frame_valid", n_res, dtype=torch.uint8
        ).bool()
        frame_action_valid = _vector(
            graph,
            "sidecar_prot_res_frame_action_valid",
            n_res,
            dtype=torch.uint8,
        ).bool()
        frame_target_valid = _vector(
            graph,
            "sidecar_target_res_frame_valid_mask",
            n_res,
            dtype=torch.uint8,
        ).bool()
        common = _vector(
            graph, "sidecar_common_res_mask", n_res, dtype=torch.uint8
        ).bool()
        missing = _vector(
            graph, "sidecar_missing_residue_mask", n_res, dtype=torch.uint8
        ).bool()
        expected_frame_valid = holo_valid & frame_topology_valid
        frame_target_mask_consistent = torch.equal(
            frame_target_valid, expected_frame_valid
        ) and not bool((frame_target_valid & ~common).any())
        if not frame_target_mask_consistent:
            failures.append("RES_FRAME_TARGET_MASK_SEMANTICS_MISMATCH")
        frame_supervision_valid = frame_target_valid & frame_action_valid
        missing_mask_consistent = torch.equal(missing, ~common)
        if not missing_mask_consistent:
            failures.append("MISSING_COMMON_MASK_COMPLEMENT_MISMATCH")
        target_res_tr = _matrix(
            graph, "sidecar_target_res_tr_by_res", n_res, 3
        )
        target_res_rot = _matrix(
            graph, "sidecar_target_res_rot_by_res", n_res, 3
        )
        frame_loss_weight = _vector(
            graph,
            "target_res_frame_loss_weight",
            n_res,
            dtype=torch.float64,
        )
        frame_action_mask = frame_target_valid & frame_action_valid
        if not torch.equal(frame_loss_weight > 0.0, frame_action_mask):
            failures.append("RES_FRAME_LOSS_WEIGHT_MASK_MISMATCH")
        alignment_res_rot = _matrix(
            graph, "sidecar_res_frame_rotvec_delta", n_res, 3
        )
        if not torch.allclose(
            target_res_rot, alignment_res_rot, atol=1e-6, rtol=0.0
        ):
            failures.append("RES_FRAME_ROT_TARGET_ALIGNMENT_MISMATCH")
        ca_replay = prot_res_pos + target_res_tr
        ca_replay_rmsd = _rmsd(
            ca_replay[frame_target_valid], holo_res[frame_target_valid]
        )
        ca_replay_max = _max_atom_error(
            ca_replay[frame_target_valid], holo_res[frame_target_valid]
        )
        if ca_replay_max is not None and ca_replay_max > 1e-5:
            failures.append("RES_FRAME_CA_TRANSLATION_REPLAY_MISMATCH")

        atom_keys = [str(x) for x in graph["sidecar_protein_atom_keys"]]
        input_atom_keys = _atom_key_rows(graph)
        atom_order_full_ok = atom_keys == input_atom_keys
        if not atom_order_full_ok:
            failures.append("PROTEIN_INPUT_TARGET_ATOM_ORDER_MISMATCH")
        n_protein_atom = len(atom_keys)
        atom_pos_apo = _matrix(
            graph, "sidecar_protein_atom_pos_apo", n_protein_atom, 3
        )
        atom_pos_holo = _matrix(
            graph,
            "sidecar_protein_atom_pos_holo_aligned",
            n_protein_atom,
            3,
        )
        atom_holo_valid = _vector(
            graph,
            "sidecar_protein_atom_holo_valid",
            n_protein_atom,
            dtype=torch.uint8,
        ).bool()
        atom_res_index = _vector(
            graph,
            "sidecar_protein_atom_res_index",
            n_protein_atom,
            dtype=torch.long,
        )
        atom_res_index_valid = not bool(
            ((atom_res_index < 0) | (atom_res_index >= n_res)).any()
        )
        if not atom_res_index_valid:
            failures.append("PROTEIN_ATOM_RES_INDEX_OUT_OF_RANGE")
        input_atom_pos = _matrix(
            graph, "sidecar_prot_atom_pos", n_protein_atom, 3
        )
        input_atom_res_index = _vector(
            graph,
            "sidecar_prot_atom_res_index",
            n_protein_atom,
            dtype=torch.long,
        )
        if not torch.equal(atom_res_index, input_atom_res_index):
            failures.append("PROTEIN_INPUT_TARGET_ATOM_RES_INDEX_MISMATCH")
        if not torch.allclose(atom_pos_apo, input_atom_pos, atol=1e-5, rtol=0.0):
            failures.append("PROTEIN_INPUT_TARGET_APO_ATOM_XYZ_MISMATCH")
        _finite(atom_pos_apo, key="protein_atom_pos_apo")
        if bool(atom_holo_valid.any()):
            _finite(
                atom_pos_holo[atom_holo_valid],
                key="protein_atom_pos_holo_aligned_valid",
            )

        chi_topology_valid = _tensor(
            graph["sidecar_prot_chi_input_valid"]
        ).reshape(-1).bool()
        n_chi = int(chi_topology_valid.numel())
        chi_target_observed = _vector(
            graph,
            "target_chi_valid",
            n_chi,
            dtype=torch.uint8,
        ).bool()
        chi_action_valid = _vector(
            graph,
            "sidecar_prot_chi_action_valid",
            n_chi,
            dtype=torch.uint8,
        ).bool()
        if bool((chi_target_observed & ~chi_topology_valid).any()):
            failures.append("CHI_TARGET_MASK_EXCEEDS_TOPOLOGY_MASK")
        chi_res_index = _vector(
            graph,
            "sidecar_prot_chi_res_index",
            n_chi,
            dtype=torch.long,
        )
        chi_order = _vector(
            graph,
            "sidecar_prot_chi_order",
            n_chi,
            dtype=torch.long,
        )
        chi_res_index_valid = not (
            n_chi
            and bool(
                ((chi_res_index < 0) | (chi_res_index >= n_res)).any()
            )
        )
        if not chi_res_index_valid:
            failures.append("CHI_RES_INDEX_OUT_OF_RANGE")
        chi_order_valid = not (
            n_chi and bool(((chi_order < 1) | (chi_order > 4)).any())
        )
        if not chi_order_valid:
            failures.append("CHI_ORDER_OUT_OF_RANGE")
        chi_target_mask_consistent = not bool(
            (chi_target_observed & ~chi_topology_valid).any()
        )
        chi_delta = _vector(
            graph,
            "sidecar_target_chi_by_flex_chi",
            n_chi,
            dtype=torch.float64,
        )
        chi_apo = _vector(
            graph,
            "sidecar_chi_apo_by_flex_chi",
            n_chi,
            dtype=torch.float64,
        )
        chi_holo = _vector(
            graph,
            "sidecar_chi_holo_by_flex_chi",
            n_chi,
            dtype=torch.float64,
        )
        chi_period = _vector(
            graph, "sidecar_prot_chi_period_rad", n_chi, dtype=torch.float64
        )
        chi_replay_error = chi_angle_replay_error(chi_apo, chi_delta, chi_holo, chi_period)
        chi_loss_weight = _vector(
            graph,
            "target_chi_loss_weight",
            n_chi,
            dtype=torch.float64,
        )
        chi_target_valid = chi_target_observed & chi_action_valid
        chi_replay_valid = chi_replay_error[chi_target_valid]
        chi_angle_replay_mean = (
            float(chi_replay_valid.mean().item())
            if chi_replay_valid.numel()
            else None
        )
        chi_angle_replay_max = (
            float(chi_replay_valid.max().item())
            if chi_replay_valid.numel()
            else None
        )
        if chi_angle_replay_max is not None and chi_angle_replay_max > 1e-5:
            failures.append("CHI_ANGLE_REPLAY_MISMATCH")
        chi_loss_mask_consistent = torch.equal(
            chi_loss_weight > 0.0, chi_target_valid
        )
        if not chi_loss_mask_consistent:
            failures.append("CHI_LOSS_WEIGHT_MASK_MISMATCH")

        frame_xyz, frame_chi_xyz = replay_protein_frame_and_chi(
            atom_pos_apo=atom_pos_apo,
            atom_res_index=atom_res_index,
            apo_res_pos=apo_res,
            target_res_translation=target_res_tr,
            target_res_rotation=target_res_rot,
            frame_valid_mask=frame_supervision_valid,
            chi_delta=chi_delta,
            chi_axis_bonds=graph["sidecar_prot_chi_axis_bonds"],
            chi_group_index=graph["sidecar_prot_chi_group_index"],
            chi_group_cid=graph["sidecar_prot_chi_group_cid"],
            chi_valid_mask=chi_target_valid,
        )
        coordinate_errors = chi_coordinate_replay_error(
            frame_chi_xyz, _tensor(graph["sidecar_prot_chi_quad"], dtype=torch.long),
            chi_holo, chi_period, chi_target_valid,
        )
        coordinate_error_max = (
            float(coordinate_errors.max()) if coordinate_errors.numel() else None
        )
        if coordinate_error_max is not None and coordinate_error_max > 1e-5:
            failures.append("CHI_COORDINATE_REPLAY_MISMATCH")
        if not atom_res_index_valid:
            raise ValueError("PROTEIN_ATOM_RES_INDEX_OUT_OF_RANGE")
        target_atom_mask = (
            atom_holo_valid & frame_supervision_valid[atom_res_index]
        )
        sidechain_mask = _vector(
            graph,
            "sidecar_protein_atom_is_sidechain",
            n_protein_atom,
            dtype=torch.uint8,
        ).bool()
        frame_atom_rmsd = _rmsd(
            frame_xyz[target_atom_mask], atom_pos_holo[target_atom_mask]
        )
        frame_chi_atom_rmsd = _rmsd(
            frame_chi_xyz[target_atom_mask], atom_pos_holo[target_atom_mask]
        )
        frame_sidechain_rmsd = _rmsd(
            frame_xyz[target_atom_mask & sidechain_mask],
            atom_pos_holo[target_atom_mask & sidechain_mask],
        )
        frame_chi_sidechain_rmsd = _rmsd(
            frame_chi_xyz[target_atom_mask & sidechain_mask],
            atom_pos_holo[target_atom_mask & sidechain_mask],
        )

        residue_chains = list(graph["prot_res_chain"])
        residue_resseq = [
            int(x)
            for x in _tensor(graph["prot_res_resseq"], dtype=torch.long)
            .reshape(-1)
            .tolist()
        ]
        residue_icodes = list(graph["prot_res_icode"])
        if not (
            len(residue_chains)
            == len(residue_resseq)
            == len(residue_icodes)
            == n_res
        ):
            raise ValueError("PROTEIN_RESIDUE_IDENTITY_SHAPE_MISMATCH")
        peptide: dict[str, Any] = {}
        peptide_missing_pairs: dict[str, int] = {}
        peptide_numbering_gaps: dict[str, int] = {}
        coordinate_sets = {
            "apo": (atom_pos_apo, torch.ones_like(atom_holo_valid)),
            "holo_target": (atom_pos_holo, atom_holo_valid),
            "frame_only_oracle": (frame_xyz, target_atom_mask),
            "frame_chi_oracle": (frame_chi_xyz, target_atom_mask),
        }
        for label, (positions, validity) in coordinate_sets.items():
            values, missing_pairs, numbering_gaps = peptide_cn_distances(
                atom_keys=atom_keys,
                atom_res_index=atom_res_index,
                positions=positions,
                atom_valid=validity,
                residue_chains=residue_chains,
                residue_resseq=residue_resseq,
                residue_icodes=residue_icodes,
                peptide_atom_pair_index=graph[
                    "sidecar_prot_peptide_atom_pair_index"
                ],
            )
            peptide[label] = _distance_stats(
                values, fracture_cutoff=peptide_fracture_cutoff
            )
            peptide_missing_pairs[label] = missing_pairs
            peptide_numbering_gaps[label] = numbering_gaps

        missing_stats = _missing_run_stats(missing, residue_chains)
        stable_mask = _vector(
            graph, "sidecar_stable_core_mask", n_res, dtype=torch.uint8
        ).bool()
        stable_valid_value = _tensor(
            graph["sidecar_stable_core_valid"], dtype=torch.uint8
        ).reshape(-1)
        if int(stable_valid_value.numel()) != 1:
            raise ValueError("STABLE_CORE_VALID_SHAPE_MISMATCH")
        stable_mode = str(graph.get("target_alignment_protocol", ""))
        stable_fallback = not bool(stable_valid_value[0])
        if str(graph.get("alignment_visibility", "")) != "TARGET_ONLY_ALIGNMENT_GAUGE":
            failures.append("TARGET_ALIGNMENT_VISIBILITY_MISMATCH")
        stable_core_mask_consistent = not bool((stable_mask & ~common).any())
        if not stable_core_mask_consistent:
            failures.append("STABLE_CORE_MASK_EXCEEDS_COMMON_RESIDUES")
        mapping_checks = protein_mapping_frame_checks(
            residue_pos=prot_res_pos, frame_origin=apo_res,
            input_frame_valid=frame_topology_valid, common_res=common,
            atom_res_index=atom_res_index, atom_target_valid=atom_holo_valid,
        )
        if not mapping_checks["input_frame_origins_match"]:
            failures.append("INPUT_ALIGNMENT_APO_RES_ORDER_MISMATCH")
        atom_target_mask_consistent = mapping_checks["atom_target_subset_of_mapped"]
        if not atom_target_mask_consistent:
            failures.append("PROTEIN_ATOM_TARGET_MASK_EXCEEDS_RESIDUE_MAPPING")
        frame_loss_mask_consistent = torch.equal(
            frame_loss_weight > 0.0, frame_supervision_valid
        )

        return {
            "raw_sample_id": raw_sample_id,
            "sample_directory": sample_dir.name,
            "sample_uid": str(manifest["sample_uid"]),
            "contract_ok": len(failures) == 0,
            "contract_failures": failures,
            "warnings": warnings,
            "ligand": {
                "atom_count": n_lig,
                "identity_uid_consistent": identity_ok,
                "atom_order_uid_consistent": atom_order_ok,
                "reachability": reachability,
            },
            "protein": {
                "residue_count": n_res,
                "protein_atom_count": n_protein_atom,
                "input_target_atom_order_consistent": atom_order_full_ok,
                "mask_consistency": {
                    "frame_target_exact": frame_target_mask_consistent,
                    "frame_loss_exact": frame_loss_mask_consistent,
                    "chi_target_exact": chi_target_mask_consistent,
                    "chi_loss_exact": chi_loss_mask_consistent,
                    "atom_target_subset_of_mapped": atom_target_mask_consistent,
                    "missing_is_common_complement": missing_mask_consistent,
                    "stable_core_subset_of_common": stable_core_mask_consistent,
                },
                "mapped_residue_n": int(common.sum().item()),
                "mapped_residue_frac": (
                    float(common.to(torch.float64).mean().item())
                    if n_res
                    else None
                ),
                "frame_topology_valid_n": int(frame_topology_valid.sum().item()),
                "frame_target_valid_n": int(frame_target_valid.sum().item()),
                "frame_target_coverage_all_res": (
                    float(frame_target_valid.to(torch.float64).mean().item())
                    if n_res
                    else None
                ),
                "frame_target_coverage_mapped_res": (
                    int(frame_target_valid.sum().item())
                    / int(common.sum().item())
                    if bool(common.any())
                    else None
                ),
                "frame_ca_oracle_rmsd": ca_replay_rmsd,
                "frame_ca_oracle_max_error": ca_replay_max,
                "chi_topology_valid_n": int(chi_topology_valid.sum().item()),
                "chi_target_valid_n": int(chi_target_valid.sum().item()),
                "chi_target_coverage_topology": (
                    int(chi_target_valid.sum().item())
                    / int(chi_topology_valid.sum().item())
                    if bool(chi_topology_valid.any())
                    else None
                ),
                "chi_angle_oracle_mean_abs_error_rad": chi_angle_replay_mean,
                "chi_angle_oracle_max_abs_error_rad": chi_angle_replay_max,
                "chi_coordinate_oracle_evaluable_n": int(coordinate_errors.numel()),
                "chi_coordinate_oracle_mean_abs_error_rad": (
                    float(coordinate_errors.mean()) if coordinate_errors.numel() else None
                ),
                "chi_coordinate_oracle_max_abs_error_rad": coordinate_error_max,
                "full_atom_target_valid_n": int(target_atom_mask.sum().item()),
                "frame_only_oracle_atom_rmsd": frame_atom_rmsd,
                "frame_chi_oracle_atom_rmsd": frame_chi_atom_rmsd,
                "frame_only_oracle_sidechain_rmsd": frame_sidechain_rmsd,
                "frame_chi_oracle_sidechain_rmsd": frame_chi_sidechain_rmsd,
                "stable_core_selection_mode": stable_mode,
                "stable_core_fallback": stable_fallback,
                "stable_core_valid": bool(stable_valid_value[0]),
                "stable_core_residue_n": int(stable_mask.sum().item()),
                "stable_core_residue_frac": (
                    float(stable_mask.to(torch.float64).mean().item())
                    if n_res
                    else None
                ),
                "missing": missing_stats,
                "peptide_cn": peptide,
                "peptide_missing_atom_pairs": peptide_missing_pairs,
                "peptide_numbering_gaps": peptide_numbering_gaps,
            },
        }
    except Exception as exc:
        return {
            "raw_sample_id": raw_sample_id,
            "sample_directory": sample_dir.name,
            "sample_uid": str(manifest.get("sample_uid", "")),
            "contract_ok": False,
            "contract_failures": [
                f"AUDIT_EXCEPTION:{type(exc).__name__}:{exc}"
            ],
            "warnings": warnings,
        }


def _values(rows: Sequence[Mapping[str, Any]], path: Sequence[str]) -> list[float]:
    values: list[float] = []
    for row in rows:
        value: Any = row
        for key in path:
            if not isinstance(value, Mapping) or key not in value:
                value = None
                break
            value = value[key]
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.append(float(value))
    return values


def _distribution(values: Iterable[float]) -> dict[str, Any]:
    ordered = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not ordered:
        return {"n": 0, "min": None, "mean": None, "median": None, "p90": None, "max": None}
    p90_index = min(len(ordered) - 1, math.ceil(0.90 * len(ordered)) - 1)
    return {
        "n": len(ordered),
        "min": ordered[0],
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "p90": ordered[p90_index],
        "max": ordered[-1],
    }


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    failure_counter: Counter[str] = Counter()
    stable_modes: Counter[str] = Counter()
    reachability_codes: Counter[str] = Counter()
    for row in rows:
        failure_counter.update(str(x) for x in row.get("contract_failures", []))
        protein = row.get("protein", {})
        ligand = row.get("ligand", {})
        if isinstance(protein, Mapping):
            stable_modes[str(protein.get("stable_core_selection_mode", ""))] += 1
        if isinstance(ligand, Mapping):
            reachability = ligand.get("reachability", {})
            if isinstance(reachability, Mapping):
                reachability_codes.update(
                    str(x) for x in reachability.get("failure_codes", [])
                )
    metric_paths = {
        "ligand_optimized_reachable_rmsd": (
            "ligand", "reachability", "optimized_reachable_rmsd"
        ),
        "ligand_target_theta_replay_rmsd": (
            "ligand", "reachability", "target_theta_replay_rmsd"
        ),
        "protein_frame_target_coverage_all_res": (
            "protein", "frame_target_coverage_all_res"
        ),
        "protein_chi_target_coverage_topology": (
            "protein", "chi_target_coverage_topology"
        ),
        "protein_chi_coordinate_oracle_max_abs_error_rad": (
            "protein", "chi_coordinate_oracle_max_abs_error_rad"
        ),
        "protein_frame_only_oracle_atom_rmsd": (
            "protein", "frame_only_oracle_atom_rmsd"
        ),
        "protein_frame_chi_oracle_atom_rmsd": (
            "protein", "frame_chi_oracle_atom_rmsd"
        ),
        "protein_frame_only_oracle_sidechain_rmsd": (
            "protein", "frame_only_oracle_sidechain_rmsd"
        ),
        "protein_frame_chi_oracle_sidechain_rmsd": (
            "protein", "frame_chi_oracle_sidechain_rmsd"
        ),
        "protein_missing_residue_frac": (
            "protein", "missing", "missing_residue_frac"
        ),
        "protein_missing_segment_max_len": (
            "protein", "missing", "missing_segment_max_len"
        ),
        "protein_stable_core_residue_frac": (
            "protein", "stable_core_residue_frac"
        ),
        "peptide_holo_fracture_frac": (
            "protein", "peptide_cn", "holo_target", "fracture_frac"
        ),
        "peptide_frame_only_fracture_frac": (
            "protein", "peptide_cn", "frame_only_oracle", "fracture_frac"
        ),
        "peptide_frame_chi_fracture_frac": (
            "protein", "peptide_cn", "frame_chi_oracle", "fracture_frac"
        ),
    }
    contract_ok_n = sum(bool(row.get("contract_ok", False)) for row in rows)
    protein_rows = [
        row for row in rows if isinstance(row.get("protein"), Mapping)
    ]
    ligand_rows = [
        row for row in rows if isinstance(row.get("ligand"), Mapping)
    ]
    fallback_n = sum(
        bool(row["protein"].get("stable_core_fallback", False))
        for row in protein_rows
    )
    reachable_values = _values(
        rows,
        ("ligand", "reachability", "optimized_reachable_rmsd"),
    )
    reachability_threshold_counts = {
        threshold: sum(value > threshold for value in reachable_values)
        for threshold in (0.5, 1.0, 2.0)
    }
    protein_atom_order_ok_n = sum(
        bool(row["protein"].get("input_target_atom_order_consistent", False))
        for row in protein_rows
    )
    protein_mask_contract_ok_n = sum(
        bool(mask_values)
        and all(bool(value) for value in mask_values.values())
        for row in protein_rows
        for mask_values in [row["protein"].get("mask_consistency", {})]
        if isinstance(mask_values, Mapping)
    )
    ligand_atom_order_ok_n = sum(
        bool(row["ligand"].get("atom_order_uid_consistent", False))
        for row in ligand_rows
    )
    return {
        "contract_version": SCIENTIFIC_AUDIT_CONTRACT,
        "pt_contract_version": PT_V2_CONTRACT,
        "status": "PASS" if contract_ok_n == len(rows) else "FAIL",
        "acceptance_scope": "DATA_CONTRACT_AND_REPLAY_CONSISTENCY",
        "geometry_quality_gate": "REQUIRES_DISTRIBUTION_REVIEW",
        "full_pt_authorized": False,
        "sample_n": len(rows),
        "contract_ok_n": contract_ok_n,
        "contract_bad_n": len(rows) - contract_ok_n,
        "stable_core_evaluable_n": len(protein_rows),
        "stable_core_fallback_n": fallback_n,
        "stable_core_fallback_frac": (
            fallback_n / len(protein_rows) if protein_rows else None
        ),
        "ligand_reachability_evaluable_n": len(reachable_values),
        "ligand_optimized_reachable_rmsd_gt_2A_n": (
            reachability_threshold_counts[2.0]
        ),
        "ligand_optimized_reachable_rmsd_gt_2A_frac": (
            reachability_threshold_counts[2.0] / len(reachable_values)
            if reachable_values
            else None
        ),
        "ligand_optimized_reachable_rmsd_thresholds": {
            f"gt_{threshold:g}A": {
                "n": count,
                "frac": count / len(reachable_values) if reachable_values else None,
            }
            for threshold, count in reachability_threshold_counts.items()
        },
        "ligand_atom_order_consistent_n": ligand_atom_order_ok_n,
        "ligand_atom_order_evaluable_n": len(ligand_rows),
        "protein_atom_order_consistent_n": protein_atom_order_ok_n,
        "protein_atom_order_evaluable_n": len(protein_rows),
        "protein_mask_contract_consistent_n": protein_mask_contract_ok_n,
        "protein_mask_contract_evaluable_n": len(protein_rows),
        "stable_core_selection_mode_counts": dict(sorted(stable_modes.items())),
        "torsion_reachability_failure_code_counts": dict(
            sorted(reachability_codes.items())
        ),
        "contract_failure_counts": dict(sorted(failure_counter.items())),
        "distributions": {
            name: _distribution(_values(rows, path))
            for name, path in metric_paths.items()
        },
        "interpretation_boundary": {
            "high_reachability_error": (
                "scientific diagnostic, not an automatic exclusion decision"
            ),
            "frame_chi_oracle": (
                "frame-then-chi replay using the current persisted action topology; "
                "residual measures freedom-set reachability and target quality"
            ),
            "stable_core": (
                "TARGET-side audit only; this does not authorize holo-derived "
                "stable-core conditioning in blind inference"
            ),
        },
    }


def _audit_batch(loader, input_loader, indices, *, peptide_fracture_cutoff):
    selected = [loader.load_index(index) for index in indices]
    packed = collate_strict_pt_v2(selected)
    if packed.targets is None:
        raise RuntimeError("SCIENTIFIC_AUDIT_STRICT_COLLATE_TARGETS_MISSING")
    for pointer, values, label in (
        ("lig_ptr", "lig_atom_feat", "LIG"),
        ("res_ptr", "prot_res_pos", "RES"),
        ("prot_atom_ptr", "prot_atom_pos_apo", "ATOM"),
    ):
        if int(packed.inputs[pointer][-1]) != int(packed.inputs[values].shape[0]):
            raise RuntimeError(f"SCIENTIFIC_AUDIT_STRICT_COLLATE_{label}_PTR_MISMATCH")
    del packed
    rows = {}
    for index, sample in zip(indices, selected):
        # Independent INPUT_ONLY load is deliberate: reusing the training
        # object here would no longer test TARGET visibility isolation.
        input_sample = input_loader.load_index(index)
        opened = sum(int(path.startswith("target/")) for path in input_sample.opened_artifacts)
        if opened:
            raise RuntimeError(f"INPUT_ONLY_LOADER_OPENED_TARGET_ARTIFACTS:{opened}")
        del input_sample
        sample_dir, manifest = loader._manifest(index)
        rows[index] = _audit_loaded(sample_dir, manifest, sample,
                                   peptide_fracture_cutoff=peptide_fracture_cutoff)
    return rows


def audit_pt_v2_scientific_contract(
    *,
    pt_root: str | Path,
    output_dir: str | Path,
    fixed_sample_manifest: str | Path | None = None,
    workers: int = 24,
    limit: int = 0,
    peptide_fracture_cutoff: float = 2.0,
) -> dict[str, Any]:
    root = Path(pt_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"SCIENTIFIC_AUDIT_OUTPUT_NOT_EMPTY:{output}")
    output.mkdir(parents=True, exist_ok=True)
    workers = int(workers)
    if workers < 1 or workers > 24:
        raise ValueError("workers must be in [1, 24]")
    root_manifest_path = root / "root_manifest.json"
    root_manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
    profile = BuildProfile(str(root_manifest.get("profile", "")))
    if profile is BuildProfile.INPUT_ONLY:
        raise ValueError("SCIENTIFIC_AUDIT_REQUIRES_TARGET_PROFILE")
    loader = StrictPTV2Loader(root, profile=profile)
    input_loader = StrictPTV2Loader(root, profile=BuildProfile.INPUT_ONLY)
    if len(loader) != len(input_loader):
        raise RuntimeError("PT_V2_VERIFY_LOADER_LENGTH_MISMATCH")
    by_raw_id: dict[str, int] = {}
    for index in range(len(loader)):
        _, manifest = loader._manifest(index)
        raw_id = str(manifest["raw_sample_id"])
        if raw_id in by_raw_id:
            raise ValueError(f"DUPLICATE_RAW_SAMPLE_ID:{raw_id}")
        by_raw_id[raw_id] = index
    fixed_ids, fixed_sha256 = load_fixed_sample_manifest(fixed_sample_manifest)
    if fixed_ids:
        missing = [raw_id for raw_id in fixed_ids if raw_id not in by_raw_id]
        if missing:
            raise ValueError(
                "SCIENTIFIC_AUDIT_FIXED_SAMPLES_MISSING:" + ",".join(missing)
            )
        indices = [by_raw_id[raw_id] for raw_id in fixed_ids]
    else:
        indices = list(range(len(loader)))
    if int(limit) > 0:
        indices = indices[: int(limit)]
    if not indices:
        raise ValueError("SCIENTIFIC_AUDIT_NO_SAMPLES_SELECTED")

    strict_collate_batches = (len(indices) + 3) // 4

    run_config = {
        "contract_version": SCIENTIFIC_AUDIT_CONTRACT,
        "pt_root": str(root),
        "pt_root_manifest_sha256": sha256_file(root_manifest_path),
        "pt_contract_version": PT_V2_CONTRACT,
        "profile": profile.value,
        "fixed_sample_manifest": (
            str(Path(fixed_sample_manifest).expanduser().resolve())
            if fixed_sample_manifest
            else ""
        ),
        "fixed_sample_manifest_sha256": fixed_sha256,
        "selected_sample_n": len(indices),
        "strict_collate_batch_n": strict_collate_batches,
        "strict_collate_batch_size_max": 4,
        "limit": int(limit),
        "workers": workers,
        "execution_contract": "strict-collate-scientific-fused-v1",
        "peptide_fracture_cutoff_angstrom": float(peptide_fracture_cutoff),
        "software_versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
    }
    _write_json(output / "run_config.json", run_config)
    rows_by_index: dict[int, dict[str, Any]] = {}
    print(f"[PT_V2_COMBINED_VERIFY_START] samples={len(indices)} workers={workers}", flush=True)
    with ThreadPoolExecutor(max_workers=min(workers, strict_collate_batches)) as pool:
        # Bounded windows: never hold the full dataset's loaded tensors/futures.
        for start in range(0, len(indices), 4 * workers):
            window = indices[start:start + 4 * workers]
            futures = [pool.submit(_audit_batch, loader, input_loader, window[offset:offset + 4],
                                   peptide_fracture_cutoff=float(peptide_fracture_cutoff))
                       for offset in range(0, len(window), 4)]
            for future in as_completed(futures):
                rows_by_index.update(future.result())
            print(f"[PT_V2_COMBINED_VERIFY_PROGRESS] completed={len(rows_by_index)}/{len(indices)}", flush=True)
    rows = [rows_by_index[index] for index in indices]
    jsonl = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in rows
    )
    _atomic_write(output / "sample_audit.jsonl", jsonl.encode("utf-8"))
    tsv_lines = [
        "raw_sample_id\tcontract_ok\toptimized_reachable_rmsd\t"
        "frame_target_coverage_all_res\tchi_target_coverage_topology\t"
        "frame_only_atom_rmsd\tframe_chi_atom_rmsd\t"
        "stable_core_mode\tstable_core_fallback\tcontract_failures"
    ]
    for row in rows:
        ligand = row.get("ligand", {})
        protein = row.get("protein", {})
        reachability = (
            ligand.get("reachability", {}) if isinstance(ligand, Mapping) else {}
        )
        tsv_lines.append(
            "\t".join(
                [
                    str(row.get("raw_sample_id", "")),
                    "1" if bool(row.get("contract_ok", False)) else "0",
                    str(reachability.get("optimized_reachable_rmsd", "")),
                    str(protein.get("frame_target_coverage_all_res", "")),
                    str(protein.get("chi_target_coverage_topology", "")),
                    str(protein.get("frame_only_oracle_atom_rmsd", "")),
                    str(protein.get("frame_chi_oracle_atom_rmsd", "")),
                    str(protein.get("stable_core_selection_mode", "")),
                    "1" if bool(protein.get("stable_core_fallback", False)) else "0",
                    "|".join(str(x) for x in row.get("contract_failures", [])),
                ]
            )
        )
    _atomic_write(
        output / "sample_audit.tsv", ("\n".join(tsv_lines) + "\n").encode("utf-8")
    )
    summary = _summary(rows)
    summary["strict_verification"] = {
        "n_training_samples_verified": len(indices),
        "n_input_only_samples_verified": len(indices),
        "input_only_target_open_count": 0,
        "strict_collate_batch_n": strict_collate_batches,
        "execution_contract": "strict-collate-scientific-fused-v1",
    }
    _write_json(output / "summary.json", summary)
    evidence = {
        "contract_version": SCIENTIFIC_AUDIT_CONTRACT,
        "input": {
            "pt_root_manifest": str(root_manifest_path),
            "pt_root_manifest_sha256": sha256_file(root_manifest_path),
            "fixed_sample_manifest_sha256": fixed_sha256,
        },
        "outputs": {
            path.name: sha256_file(path)
            for path in sorted(output.iterdir())
            if path.is_file() and path.name != "evidence_hashes.json"
        },
    }
    _write_json(output / "evidence_hashes.json", evidence)
    return summary
