from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch


def _load_pt(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    obj = torch.load(path, map_location="cpu")
    return obj if isinstance(obj, dict) else {}


def _tensor(x: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.to(dtype=dtype)
    try:
        return torch.as_tensor(x, dtype=dtype)
    except Exception:
        return torch.zeros((0,), dtype=dtype)


def _fix_1d(x: Any, n: int, dtype: torch.dtype, fill: float = 0.0) -> torch.Tensor:
    if n <= 0:
        return torch.zeros((0,), dtype=dtype)
    t = _tensor(x, dtype).view(-1)
    if int(t.numel()) == n:
        return t
    if int(t.numel()) > n:
        return t[:n].contiguous()
    return torch.cat([t, torch.full((n - int(t.numel()),), fill, dtype=dtype)], dim=0)


def _fix_2d(x: Any, n: int, d: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    t = _tensor(x, dtype)
    if t.numel() == 0:
        return torch.zeros((n, d), dtype=dtype)
    if t.ndim == 1 and int(t.numel()) % d == 0:
        t = t.view(-1, d)
    if t.ndim != 2 or int(t.shape[-1]) != d:
        return torch.zeros((n, d), dtype=dtype)
    if int(t.shape[0]) == n:
        return t.contiguous()
    if int(t.shape[0]) > n:
        return t[:n].contiguous()
    pad = torch.zeros((n - int(t.shape[0]), d), dtype=dtype)
    return torch.cat([t, pad], dim=0)


def _wrap_pi(x: torch.Tensor) -> torch.Tensor:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def _infer_chi_slot_from_res_index(chi_res_index: torch.Tensor) -> torch.Tensor:
    if chi_res_index.numel() == 0:
        return chi_res_index.new_zeros((0,), dtype=torch.long)
    chi_res = chi_res_index.long().view(-1)
    ar = torch.arange(int(chi_res.numel()), dtype=torch.long)
    group_start_flag = torch.ones_like(chi_res, dtype=torch.bool)
    group_start_flag[1:] = chi_res[1:] != chi_res[:-1]
    group_start = torch.cummax(torch.where(group_start_flag, ar, torch.zeros_like(ar)), dim=0).values
    slot = ar - group_start
    return torch.where(chi_res >= 0, slot, torch.full_like(slot, -1))


def _lig_holo_pos(graph: dict[str, Any], align: dict[str, Any], bridge: dict[str, Any]) -> torch.Tensor:
    n_atom = int(_tensor(graph.get("lig_atom_feat", torch.zeros((0, 0)))).shape[0])
    for src in (align, bridge, graph):
        for key in ("ligand_holo_pos_apo", "target_lig_holo_pos_apo", "lig_atom_pos_crystal", "lig_atom_pos_proj"):
            x = _fix_2d(src.get(key, None), n_atom, 3)
            if int(x.shape[0]) == n_atom and float(x.abs().sum().item()) > 0.0:
                return x
    return torch.zeros((n_atom, 3), dtype=torch.float32)


def _build_endpoint_sidecar(graph: dict[str, Any], align: dict[str, Any], bridge: dict[str, Any], flex: dict[str, Any], mask: dict[str, Any]) -> dict[str, Any]:
    prot_pos = _fix_2d(graph.get("prot_res_pos", None), int(graph.get("n_res", _tensor(graph.get("prot_res_feat", torch.zeros((0, 0)))).shape[0])), 3)
    n_res = int(prot_pos.shape[0])
    lig_holo = _lig_holo_pos(graph, align, bridge)
    n_atom = int(lig_holo.shape[0])
    rot = _tensor(graph.get("rotatable_bonds", torch.zeros((0, 2))), torch.long)
    n_tor = int(rot.shape[0]) if rot.ndim == 2 else 0

    holo_res = _fix_2d(align.get("holo_res_pos_aligned", bridge.get("holo_res_pos_aligned", None)), n_res, 3)
    holo_valid = _fix_1d(align.get("holo_res_valid", bridge.get("holo_res_valid", None)), n_res, torch.uint8, 0).bool()
    if float(holo_res.abs().sum().item()) <= 0.0:
        holo_res = prot_pos.clone()
    res_tr = holo_res - prot_pos
    res_rot = _fix_2d(align.get("res_frame_rotvec_delta", bridge.get("res_frame_rotvec_delta", None)), n_res, 3)
    frame_endpoint_valid = _fix_1d(
        align.get("res_frame_valid", bridge.get("res_frame_valid", None)),
        n_res,
        torch.uint8,
        0,
    ).bool()
    frame_loss_flag = _tensor(
        mask.get("use_protein_frame_loss", torch.ones((1,))), torch.uint8
    ).view(-1)
    frame_loss_enabled = bool(frame_loss_flag[0].item()) if frame_loss_flag.numel() else True
    res_valid = frame_endpoint_valid & holo_valid
    if not frame_loss_enabled:
        res_valid.zero_()

    chi_init_deg = _fix_1d(flex.get("prot_chi_init_deg", flex.get("chi_init_deg", None)), int(_tensor(flex.get("prot_chi_init_deg", flex.get("chi_init_deg", torch.zeros((0,))))).numel()), torch.float32, 0.0)
    n_chi = int(chi_init_deg.numel())
    chi_res_index = _fix_1d(flex.get("prot_chi_res_index", flex.get("chi_res_index", None)), n_chi, torch.long, -1)
    chi_delta_table = _tensor(bridge.get("chi_delta_unwrapped_deg", align.get("chi_delta_unwrapped_deg", align.get("chi_delta_deg", None))), torch.float32)
    if chi_delta_table.ndim != 2 or int(chi_delta_table.shape[0]) != n_res:
        chi_delta_table = _tensor(align.get("chi_delta_deg", None), torch.float32)
    if chi_delta_table.ndim != 2 or int(chi_delta_table.shape[0]) != n_res:
        chi_delta_table = torch.zeros((n_res, 4), dtype=torch.float32)
    if int(chi_delta_table.shape[1]) < 4:
        chi_delta_table = torch.cat([chi_delta_table, torch.zeros((n_res, 4 - int(chi_delta_table.shape[1])), dtype=torch.float32)], dim=1)
    chi_delta_table = chi_delta_table[:, :4]
    slot = _infer_chi_slot_from_res_index(chi_res_index).clamp(0, 3)
    res_idx = chi_res_index.clamp(0, max(n_res - 1, 0))
    chi_delta = chi_delta_table[res_idx, slot] * (math.pi / 180.0) if n_chi > 0 else torch.zeros((0,), dtype=torch.float32)
    chi_apo = chi_init_deg * (math.pi / 180.0)
    chi_holo = _wrap_pi(chi_apo + chi_delta)
    chi_valid_table = _tensor(align.get("chi_valid", None), torch.uint8)
    if chi_valid_table.ndim != 2 or int(chi_valid_table.shape[0]) != n_res:
        chi_valid_table = torch.zeros((n_res, 4), dtype=torch.uint8)
    chi_valid = chi_valid_table[res_idx, slot].bool() if n_chi > 0 else torch.zeros((0,), dtype=torch.bool)
    flex_valid = _fix_1d(flex.get("prot_chi_valid", flex.get("chi_valid", None)), n_chi, torch.uint8, 0).bool()
    chi_gate_res = _fix_1d(align.get("chi_gate_mask", bridge.get("chi_gate_mask", None)), n_res, torch.uint8, 0).bool()
    chi_gate = chi_gate_res[res_idx] if n_chi > 0 else torch.zeros((0,), dtype=torch.bool)
    chi_loss_flag = _tensor(
        mask.get("use_chi_loss", torch.ones((1,))), torch.uint8
    ).view(-1)
    chi_loss_enabled = bool(chi_loss_flag[0].item()) if chi_loss_flag.numel() else True
    chi_valid = chi_valid & flex_valid
    if not chi_loss_enabled:
        chi_valid.zero_()
    chi_loss_weight = chi_valid.to(torch.float32) * (1.0 + 0.5 * chi_gate.to(torch.float32))

    stable = _fix_1d(align.get("stable_core_mask", bridge.get("stable_core_mask", None)), n_res, torch.uint8, 0)
    moving = _fix_1d(align.get("moving_res_mask", bridge.get("moving_res_mask", None)), n_res, torch.uint8, 0)
    res_loss_weight = res_valid.to(torch.float32) * (1.0 + 0.5 * moving.to(torch.float32))

    tor_deg = _fix_1d(bridge.get("ligand_torsion_delta_unwrapped_deg", align.get("ligand_torsion_delta_deg", None)), n_tor, torch.float32, 0.0)
    return {
        "target_lig_holo_pos_apo": lig_holo,
        "target_lig_tr": torch.zeros((1, 3), dtype=torch.float32),
        "target_lig_rot": torch.zeros((1, 3), dtype=torch.float32),
        "target_lig_tor": tor_deg * (math.pi / 180.0),
        "target_res_tr_by_res": res_tr,
        "target_res_rot_by_res": res_rot,
        "target_res_frame_valid_mask": res_valid.to(torch.uint8),
        "target_chi_by_flex_chi": chi_delta,
        "chi_apo_by_flex_chi": chi_apo,
        "chi_holo_by_flex_chi": chi_holo,
        "chi_delta_by_flex_chi": chi_delta,
        "chi_valid_by_flex_chi": chi_valid.to(torch.uint8),
        "chi_gate_by_flex_chi": chi_gate.to(torch.uint8),
        "chi_region_type_by_flex_chi": torch.zeros((n_chi,), dtype=torch.long),
        "chi_loss_weight_by_flex_chi": chi_loss_weight,
        "res_region_type": torch.zeros((n_res,), dtype=torch.long),
        "res_loss_weight": res_loss_weight,
        "stable_core_mask": stable,
        "moving_res_mask": moving,
        "n_valid_res_frame_target": torch.tensor([int(res_valid.sum().item())], dtype=torch.long),
        "n_valid_flex_chi_target": torch.tensor([int(chi_valid.sum().item())], dtype=torch.long),
        "chi_target_abs_mean": torch.tensor([float(chi_delta.abs()[chi_valid].mean().item()) if bool(chi_valid.any()) else 0.0], dtype=torch.float32),
        "res_frame_target_abs_mean": torch.tensor([float(res_tr.norm(dim=-1)[res_valid].mean().item()) if bool(res_valid.any()) else 0.0], dtype=torch.float32),
        "v05_schema_version": "coflowdock_pt_v05_2026_06",
    }


def _build_region_sidecar(graph: dict[str, Any], align: dict[str, Any], endpoint: dict[str, Any]) -> dict[str, Any]:
    prot_pos = _fix_2d(graph.get("prot_res_pos", None), int(graph.get("n_res", _tensor(graph.get("prot_res_feat", torch.zeros((0, 0)))).shape[0])), 3)
    n_res = int(prot_pos.shape[0])
    lig = endpoint.get("target_lig_holo_pos_apo", torch.zeros((0, 3), dtype=torch.float32))
    if torch.is_tensor(lig) and int(lig.numel()) > 0 and n_res > 0:
        dist = torch.cdist(prot_pos.to(torch.float32), lig.to(torch.float32)).min(dim=1).values
    else:
        dist = torch.full((n_res,), 1e6, dtype=torch.float32)
    contact = dist <= 4.5
    packing = (dist > 4.5) & (dist <= 8.0)
    gate = ((dist > 8.0) & (dist <= 12.0)) | _fix_1d(align.get("gate_mask", None), n_res, torch.uint8, 0).bool()
    tunnel = (dist > 12.0) & (dist <= 16.0)
    moving = _fix_1d(align.get("moving_res_mask", None), n_res, torch.uint8, 0).bool()
    stable = _fix_1d(align.get("stable_core_mask", None), n_res, torch.uint8, 0).bool()
    coupling = moving & ~(contact | packing | gate)
    region = torch.zeros((n_res,), dtype=torch.long)
    region[contact] = 1
    region[packing] = 2
    region[gate] = 3
    region[tunnel] = 4
    region[coupling] = 5
    region[stable] = 6
    pocket_center = lig.mean(dim=0) if torch.is_tensor(lig) and int(lig.numel()) > 0 else prot_pos.mean(dim=0) if n_res > 0 else torch.zeros((3,))
    depth = float(torch.clamp((8.0 - dist[contact | packing]).mean(), min=0.0).item()) if bool((contact | packing).any()) else 0.0
    buried = float((dist <= 8.0).to(torch.float32).mean().item()) if n_res > 0 else 0.0
    return {
        "region_type_by_res": region,
        "contact_mask": contact.to(torch.uint8),
        "packing_mask": packing.to(torch.uint8),
        "gate_mask": gate.to(torch.uint8),
        "tunnel_channel_mask": tunnel.to(torch.uint8),
        "coupling_mask": coupling.to(torch.uint8),
        "region_stable_core_mask": stable.to(torch.uint8),
        "region_moving_mask": moving.to(torch.uint8),
        "pocket_type_id": torch.tensor([3 if buried > 0.25 else 1], dtype=torch.long),
        "openability_score": torch.tensor([float(moving.to(torch.float32).mean().item()) if n_res > 0 else 0.0], dtype=torch.float32),
        "apo_clash_at_holo_pose": torch.tensor([float((dist < 2.2).to(torch.float32).sum().item())], dtype=torch.float32),
        "pocket_depth": torch.tensor([depth], dtype=torch.float32),
        "buriedness_score": torch.tensor([buried], dtype=torch.float32),
        "entry_accessibility_score": torch.tensor([float(gate.to(torch.float32).mean().item()) if n_res > 0 else 0.0], dtype=torch.float32),
        "conserved_score": torch.zeros((n_res,), dtype=torch.float32),
        "key_residue_score": contact.to(torch.float32),
        "mutation_sensitive_score": (contact | gate).to(torch.float32),
        "pocket_center_proxy": pocket_center.to(torch.float32),
        "v05_schema_version": "coflowdock_pt_v05_2026_06",
    }


def _build_path_sidecar(graph: dict[str, Any], align: dict[str, Any], region: dict[str, Any], endpoint: dict[str, Any]) -> dict[str, Any]:
    prot_pos = _fix_2d(graph.get("prot_res_pos", None), int(graph.get("n_res", _tensor(graph.get("prot_res_feat", torch.zeros((0, 0)))).shape[0])), 3)
    anchor_pos = _fix_2d(graph.get("anchor_pos", None), int(graph.get("n_anchor", _tensor(graph.get("anchor_feat", torch.zeros((0, 0)))).shape[0])), 3)
    lig = endpoint.get("target_lig_holo_pos_apo", torch.zeros((0, 3), dtype=torch.float32))
    pocket = lig.mean(dim=0) if torch.is_tensor(lig) and int(lig.numel()) > 0 else region.get("pocket_center_proxy", torch.zeros((3,), dtype=torch.float32))
    center = prot_pos.mean(dim=0) if int(prot_pos.numel()) > 0 else torch.zeros((3,), dtype=torch.float32)
    direction = pocket - center
    norm = float(direction.norm().item())
    if norm < 1e-6:
        direction = torch.tensor([1.0, 0.0, 0.0])
    else:
        direction = direction / norm
    entry = pocket + 8.0 * direction
    if int(anchor_pos.numel()) > 0:
        d = torch.linalg.norm(anchor_pos - entry.view(1, 3), dim=-1)
        surface = anchor_pos[int(torch.argmin(d).item())]
    else:
        surface = entry.clone()
    path = torch.stack([surface, entry, pocket], dim=0)
    anchor_label = torch.zeros((int(anchor_pos.shape[0]),), dtype=torch.uint8)
    if int(anchor_pos.numel()) > 0:
        d = torch.linalg.norm(anchor_pos - entry.view(1, 3), dim=-1)
        anchor_label[int(torch.argmin(d).item())] = 1
    return {
        "surface_anchor_pos": surface.view(1, 3).to(torch.float32),
        "entry_anchor_pos": entry.view(1, 3).to(torch.float32),
        "entry_to_pocket_vector": (pocket - entry).view(1, 3).to(torch.float32),
        "tunnel_path_points": path.to(torch.float32),
        "bottleneck_res_mask": region.get("tunnel_channel_mask", torch.zeros((int(prot_pos.shape[0]),), dtype=torch.uint8)),
        "path_progress_soft_target": torch.tensor([0.0], dtype=torch.float32),
        "anchor_entry_label": anchor_label,
        "v05_schema_version": "coflowdock_pt_v05_2026_06",
    }


def build_one(d: Path, overwrite: bool) -> dict[str, Any]:
    out_files = [
        d / "coflow_flex_endpoint_sidecar.pt",
        d / "coflow_region_mechanism_sidecar.pt",
        d / "coflow_path_probe_sidecar.pt",
    ]
    if (not overwrite) and all(p.exists() for p in out_files):
        return {"complex": d.name, "status": "exists"}
    graph = _load_pt(d / "graph.pt")
    align = _load_pt(d / "coflow_alignment_sidecar.pt")
    bridge = _load_pt(d / "coflow_bridge_sidecar.pt")
    flex = _load_pt(d / "protein_flex_topology_sidecar.pt")
    mask = _load_pt(d / "coflow_loss_mask.pt")
    if not graph:
        return {"complex": d.name, "status": "missing_graph"}
    endpoint = _build_endpoint_sidecar(graph, align, bridge, flex, mask)
    region = _build_region_sidecar(graph, align, endpoint)
    path = _build_path_sidecar(graph, align, region, endpoint)
    torch.save(endpoint, out_files[0])
    torch.save(region, out_files[1])
    torch.save(path, out_files[2])
    return {
        "complex": d.name,
        "status": "ok",
        "n_valid_res": int(endpoint["n_valid_res_frame_target"].view(-1)[0].item()),
        "n_valid_chi": int(endpoint["n_valid_flex_chi_target"].view(-1)[0].item()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build optional CoFlowDock v0.5 sidecars from v0.4 cache fields.")
    ap.add_argument("--cache_root", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", type=int, nargs="?", const=1, default=0, choices=[0, 1])
    ap.add_argument("--report", type=str, default="")
    ap.add_argument("--verbose", action="store_true", help="Print one line for every complex.")
    ap.add_argument("--log_every", type=int, default=100, help="Print compact progress every N complexes. 0 disables periodic progress.")
    args = ap.parse_args()
    root = Path(args.cache_root)
    dirs = [d for d in sorted(root.iterdir()) if d.is_dir() and (d / "graph.pt").exists()]
    if int(args.limit) > 0:
        dirs = dirs[: int(args.limit)]
    rows = []
    ok = 0
    total = len(dirs)
    for i, d in enumerate(dirs, 1):
        row = build_one(d, bool(args.overwrite))
        rows.append(row)
        if row.get("status") in {"ok", "exists"}:
            ok += 1
        if args.verbose:
            print(f"[V05] {d.name} status={row.get('status')}", flush=True)
        if int(args.log_every) > 0 and (i % int(args.log_every) == 0 or i == total):
            print(f"[PROGRESS] {i}/{total} ok={ok} fail={i - ok}", flush=True)
    ok = sum(1 for r in rows if r.get("status") in {"ok", "exists"})
    payload = {"cache_root": str(root), "n": len(rows), "ok": ok, "rows": rows}
    print(json.dumps({"cache_root": str(root), "n": len(rows), "ok": ok}, ensure_ascii=False))
    if args.report:
        Path(args.report).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
