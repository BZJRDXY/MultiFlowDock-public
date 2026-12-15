from __future__ import annotations

"""Signed-state, fragment-aware ligand torsion flow decoder.

The module is deliberately scalar/invariant internally.  It reads the current
RDKit-convention dihedral, both sides of each rotatable bond, pocket-conditioned
forces, and a small same-ligand torsion graph.  Its public result remains a
bounded angular velocity per rotatable bond.
"""

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from multiflowdock.geometry.torsion_geometry import (
    signed_dihedral_from_coords_torch,
    wrap_to_pi,
)


def _scatter_sum(x: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_zeros((dim_size,) + x.shape[1:])
    out = x.new_zeros((dim_size,) + x.shape[1:])
    out.index_add_(0, index.to(torch.long), x)
    return out


def _scatter_mean(x: torch.Tensor, index: torch.Tensor, dim_size: int, eps: float = 1e-8) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_zeros((dim_size,) + x.shape[1:])
    total = _scatter_sum(x, index, dim_size)
    count = _scatter_sum(
        torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype),
        index,
        dim_size,
    )
    return total / count.clamp_min(eps)


def _unit(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _rbf(distance: torch.Tensor, n: int, dmax: float = 16.0) -> torch.Tensor:
    d = distance.reshape(-1, 1)
    centers = torch.linspace(0.0, float(dmax), int(n), device=d.device, dtype=d.dtype)
    gamma = float(n) / max(float(dmax), 1e-6)
    return torch.exp(-gamma * (d - centers.view(1, -1)).square())


def _zero_last(module: nn.Module) -> None:
    linear = next((m for m in reversed(list(module.modules())) if isinstance(m, nn.Linear)), None)
    if linear is not None:
        nn.init.zeros_(linear.weight)
        if linear.bias is not None:
            nn.init.zeros_(linear.bias)


@dataclass
class TorsionStateFlowV3Output:
    theta_dot: torch.Tensor
    phi_current: torch.Tensor
    phi_seed: torch.Tensor
    endpoint_phase: torch.Tensor
    endpoint_velocity: torch.Tensor
    direct_residual: torch.Tensor
    quad_valid: torch.Tensor
    fragment_moving_count: torch.Tensor
    fragment_fixed_count: torch.Tensor
    state_sensitivity_proxy: torch.Tensor
    pair_edge_count: int


def build_torsion_pair_edges(
    *,
    centers: torch.Tensor,
    axes: torch.Tensor,
    bonds: torch.Tensor,
    torsion_batch: torch.Tensor,
    membership: torch.Tensor,
    rbf_n: int,
    dense_limit: int,
    nearest_topk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build directed same-ligand torsion edges and invariant edge features."""
    device = centers.device
    src_parts: list[torch.Tensor] = []
    dst_parts: list[torch.Tensor] = []
    for batch_id in torch.unique(torsion_batch, sorted=True).tolist():
        tids = torch.nonzero(torsion_batch == int(batch_id), as_tuple=False).view(-1)
        n = int(tids.numel())
        if n <= 1:
            continue
        if n <= int(dense_limit):
            dst_local = torch.arange(n, device=device).repeat_interleave(n)
            src_local = torch.arange(n, device=device).repeat(n)
            keep = src_local != dst_local
            src_parts.append(tids[src_local[keep]])
            dst_parts.append(tids[dst_local[keep]])
        else:
            distance = torch.cdist(centers[tids], centers[tids])
            distance.fill_diagonal_(float("inf"))
            k = min(max(1, int(nearest_topk)), n - 1)
            src_local = torch.topk(distance, k=k, largest=False, dim=1).indices.reshape(-1)
            dst_local = torch.arange(n, device=device).repeat_interleave(k)
            src_parts.append(tids[src_local])
            dst_parts.append(tids[dst_local])
    if not src_parts:
        empty = torch.zeros((0,), device=device, dtype=torch.long)
        return empty, empty, centers.new_zeros((0, int(rbf_n) + 8))

    src = torch.cat(src_parts, dim=0)
    dst = torch.cat(dst_parts, dim=0)
    delta = centers[src] - centers[dst]
    distance = delta.norm(dim=-1)
    direction = _unit(delta)
    axis_src = axes[src]
    axis_dst = axes[dst]
    axis_dot = (axis_src * axis_dst).sum(dim=-1)
    cross_signed = (torch.cross(axis_dst, axis_src, dim=-1) * direction).sum(dim=-1)
    share_atom = (
        (bonds[src, :, None] == bonds[dst, None, :]).any(dim=1).any(dim=1).to(centers.dtype)
    )
    overlap_n = (membership[src] & membership[dst]).sum(dim=-1).to(centers.dtype)
    overlap_den = torch.minimum(
        membership[src].sum(dim=-1), membership[dst].sum(dim=-1)
    ).to(centers.dtype).clamp_min(1.0)
    overlap = overlap_n / overlap_den
    edge = torch.cat(
        [
            _rbf(distance, int(rbf_n)),
            (distance / 10.0).unsqueeze(-1),
            axis_dot.unsqueeze(-1),
            axis_dot.abs().unsqueeze(-1),
            (axis_dst * direction).sum(dim=-1, keepdim=True),
            (axis_src * direction).sum(dim=-1, keepdim=True),
            cross_signed.unsqueeze(-1),
            share_atom.unsqueeze(-1),
            overlap.unsqueeze(-1),
        ],
        dim=-1,
    )
    return src, dst, edge


class TorsionCouplingBlock(nn.Module):
    def __init__(self, hidden: int, edge_dim: int, message_hidden: int) -> None:
        super().__init__()
        h = int(hidden)
        mh = int(message_hidden)
        pair_dim = h * 2 + int(edge_dim)
        self.message = nn.Sequential(nn.Linear(pair_dim, mh), nn.SiLU(), nn.Linear(mh, h))
        self.gate = nn.Sequential(nn.Linear(pair_dim, max(128, mh // 2)), nn.SiLU(), nn.Linear(max(128, mh // 2), 1))
        self.update = nn.Sequential(nn.Linear(h * 3, mh), nn.SiLU(), nn.Linear(mh, h))
        self.norm = nn.LayerNorm(h)

    def forward(
        self,
        z: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge: torch.Tensor,
        torsion_batch: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        if src.numel() == 0:
            return z
        pair = torch.cat([z[dst], z[src], edge.to(z.dtype)], dim=-1)
        gate = torch.sigmoid(self.gate(pair))
        message = self.message(pair) * gate
        num = _scatter_sum(message, dst, int(z.shape[0]))
        den = _scatter_sum(gate, dst, int(z.shape[0]))
        aggregate = num / den.clamp_min(1e-6)
        pooled = _scatter_mean(z, torsion_batch, int(batch_size))[torsion_batch]
        return self.norm(z + self.update(torch.cat([z, aggregate, pooled], dim=-1)))


class TorsionStateFlowV3(nn.Module):
    """Fragment-aware endpoint-phase torsion velocity field."""

    _SCALAR_DIM = 46

    def __init__(
        self,
        *,
        atom_hidden: int,
        torsion_hidden: int = 512,
        graph_blocks: int = 4,
        message_hidden: int = 768,
        rbf_n: int = 16,
        max_torsion_rad: float = math.pi,
        direct_residual_mix: float = 0.25,
        s_min: float = 0.05,
        dense_torsion_limit: int = 48,
        nearest_topk: int = 24,
        strict_inputs: bool = True,
    ) -> None:
        super().__init__()
        self.atom_hidden = int(atom_hidden)
        self.torsion_hidden = int(torsion_hidden)
        self.rbf_n = int(rbf_n)
        self.max_torsion_rad = float(max_torsion_rad)
        self.direct_residual_mix = float(direct_residual_mix)
        self.s_min = float(max(1e-4, s_min))
        self.dense_torsion_limit = int(max(2, dense_torsion_limit))
        self.nearest_topk = int(max(1, nearest_topk))
        self.strict_inputs = bool(strict_inputs)

        input_dim = self.atom_hidden * 9 + self._SCALAR_DIM
        self.state_input_norm = nn.LayerNorm(input_dim)
        self.state_encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.SiLU(),
            nn.Linear(1024, 1024),
            nn.SiLU(),
            nn.Linear(1024, self.torsion_hidden),
        )
        self.state_output_norm = nn.LayerNorm(self.torsion_hidden)
        edge_dim = self.rbf_n + 8
        self.coupling_blocks = nn.ModuleList(
            TorsionCouplingBlock(self.torsion_hidden, edge_dim, int(message_hidden))
            for _ in range(int(graph_blocks))
        )
        self.endpoint_head = nn.Sequential(
            nn.Linear(self.torsion_hidden, self.torsion_hidden),
            nn.SiLU(),
            nn.Linear(self.torsion_hidden, 2),
        )
        self.direct_head = nn.Sequential(
            nn.Linear(self.torsion_hidden, max(128, self.torsion_hidden // 2)),
            nn.SiLU(),
            nn.Linear(max(128, self.torsion_hidden // 2), 1),
        )
        _zero_last(self.endpoint_head)
        _zero_last(self.direct_head)

    def forward(
        self,
        *,
        h_l: torch.Tensor,
        v_lig: Optional[torch.Tensor],
        pos_t: torch.Tensor,
        pos_seed: Optional[torch.Tensor],
        atom_batch: torch.Tensor,
        rotatable_bonds: torch.Tensor,
        torsion_dihedral_quads: Optional[torch.Tensor],
        torsion_group_tid: torch.Tensor,
        torsion_group_index: torch.Tensor,
        torsion_batch: torch.Tensor,
        h_pool: torch.Tensor,
        g_ctx: torch.Tensor,
        lig_atom_force: torch.Tensor,
        static_torsion_prior: Optional[torch.Tensor],
        time_t: torch.Tensor,
    ) -> TorsionStateFlowV3Output:
        pos = pos_t.to(torch.float32)
        h = h_l.to(torch.float32)
        device = pos.device
        if pos.ndim != 2 or int(pos.shape[-1]) != 3:
            raise RuntimeError(f"Torsion StateFlow V3 expects pos_t [A,3], got shape={tuple(pos.shape)}")
        if h.ndim != 2 or int(h.shape[0]) != int(pos.shape[0]) or int(h.shape[1]) != self.atom_hidden:
            raise RuntimeError(
                f"Torsion StateFlow V3 h_l mismatch: expected=[{int(pos.shape[0])},{self.atom_hidden}] got={tuple(h.shape)}"
            )
        bonds = rotatable_bonds.to(device=device, dtype=torch.long).view(-1, 2)
        torsion_n = int(bonds.shape[0])
        if torsion_n == 0:
            empty = pos.new_zeros((0,))
            return TorsionStateFlowV3Output(empty, empty, empty, empty, empty, empty, empty.bool(), empty, empty, empty, 0)
        if torsion_dihedral_quads is None or not torch.is_tensor(torsion_dihedral_quads):
            raise RuntimeError("Torsion StateFlow V3 requires torsion_dihedral_quads; legacy fallback is forbidden")
        quads = torsion_dihedral_quads.to(device=device, dtype=torch.long).view(-1, 4)
        if int(quads.shape[0]) != torsion_n:
            raise RuntimeError(f"Torsion StateFlow V3 quad count mismatch: bonds={torsion_n} quads={int(quads.shape[0])}")
        tb = torsion_batch.to(device=device, dtype=torch.long).view(-1)
        if int(tb.numel()) != torsion_n:
            raise RuntimeError(f"Torsion StateFlow V3 torsion_batch mismatch: expected={torsion_n} got={int(tb.numel())}")
        atom_batch_l = atom_batch.to(device=device, dtype=torch.long).view(-1)
        atom_n = int(pos.shape[0])
        if atom_n <= 0 or int(atom_batch_l.numel()) != atom_n:
            raise RuntimeError(f"Torsion StateFlow V3 atom_batch mismatch: atoms={atom_n} batch_rows={int(atom_batch_l.numel())}")
        if h_pool.ndim != 2 or g_ctx.ndim != 2 or int(h_pool.shape[1]) != self.atom_hidden or int(g_ctx.shape[1]) != self.atom_hidden:
            raise RuntimeError(f"Torsion StateFlow V3 pooled-context mismatch: h_pool={tuple(h_pool.shape)} g_ctx={tuple(g_ctx.shape)}")
        batch_size = int(h_pool.shape[0])
        if batch_size <= 0 or int(g_ctx.shape[0]) != batch_size or int(time_t.numel()) != batch_size:
            raise RuntimeError(
                f"Torsion StateFlow V3 batch-size mismatch: h_pool={batch_size} g_ctx={int(g_ctx.shape[0])} time={int(time_t.numel())}"
            )
        atom_batch_valid = (atom_batch_l >= 0) & (atom_batch_l < batch_size)
        torsion_batch_valid = (tb >= 0) & (tb < batch_size)
        if self.strict_inputs and (not bool(atom_batch_valid.all()) or not bool(torsion_batch_valid.all())):
            raise RuntimeError("Torsion StateFlow V3 found out-of-range atom_batch/torsion_batch values")
        atom_batch_l = atom_batch_l.clamp(min=0, max=batch_size - 1)
        tb = tb.clamp(min=0, max=batch_size - 1)

        bond_index_valid = (bonds >= 0).all(dim=-1) & (bonds < atom_n).all(dim=-1)
        safe_bonds = bonds.clamp(min=0, max=max(atom_n - 1, 0))
        bond_distinct = safe_bonds[:, 0] != safe_bonds[:, 1]
        bond_batch_ok = (atom_batch_l[safe_bonds[:, 0]] == tb) & (atom_batch_l[safe_bonds[:, 1]] == tb)
        quad_index_valid = (quads >= 0).all(dim=-1) & (quads < atom_n).all(dim=-1)
        safe_quads = quads.clamp(min=0, max=max(atom_n - 1, 0))
        quad_batch_ok = (atom_batch_l[safe_quads] == tb[:, None]).all(dim=-1)
        quad_bond_aligned = (safe_quads[:, 1] == safe_bonds[:, 0]) & (safe_quads[:, 2] == safe_bonds[:, 1])
        schema_valid = bond_index_valid & bond_distinct & bond_batch_ok & quad_index_valid & quad_batch_ok & quad_bond_aligned
        if self.strict_inputs and not bool(schema_valid.all()):
            bad = torch.nonzero(~schema_valid, as_tuple=False).view(-1)[:16].detach().cpu().tolist()
            raise RuntimeError(
                f"Torsion StateFlow V3 strict bond/quad schema failure for torsions={bad}; "
                "quad[:,1:3] must match directed rotatable_bonds"
            )

        phi_current, quad_valid = signed_dihedral_from_coords_torch(pos, quads)
        seed_available = torch.is_tensor(pos_seed) and tuple(pos_seed.shape) == tuple(pos_t.shape)
        if self.strict_inputs and not seed_available:
            raise RuntimeError("Torsion StateFlow V3 strict mode requires lig_atom_pos_seed with the same [A,3] shape as pos_t")
        if seed_available:
            seed_pos = pos_seed.to(device=device, dtype=torch.float32)
            phi_seed, seed_valid = signed_dihedral_from_coords_torch(seed_pos, quads)
            if self.strict_inputs and (not bool(torch.isfinite(seed_pos).all()) or not bool(seed_valid.all())):
                bad = torch.nonzero(~seed_valid, as_tuple=False).view(-1)[:16].detach().cpu().tolist()
                raise RuntimeError(f"Torsion StateFlow V3 invalid seed dihedral geometry for torsions={bad}")
            phi_seed = torch.where(seed_valid, phi_seed, phi_current.detach())
        else:
            phi_seed = phi_current.detach()
            seed_valid = torch.zeros_like(quad_valid)

        group_tid = torsion_group_tid.to(device=device, dtype=torch.long).view(-1)
        group_index = torsion_group_index.to(device=device, dtype=torch.long).view(-1)
        if int(group_tid.numel()) != int(group_index.numel()):
            raise RuntimeError(
                f"Torsion StateFlow V3 torsion group row-count mismatch: tid={int(group_tid.numel())} index={int(group_index.numel())}"
            )
        membership_valid = (
            (group_tid >= 0) & (group_tid < torsion_n)
            & (group_index >= 0) & (group_index < atom_n)
        )
        if self.strict_inputs and not bool(membership_valid.all()):
            bad_rows = torch.nonzero(~membership_valid, as_tuple=False).view(-1)[:16].detach().cpu().tolist()
            raise RuntimeError(f"Torsion StateFlow V3 invalid torsion group membership rows={bad_rows}")
        group_tid = group_tid[membership_valid]
        group_index = group_index[membership_valid]
        membership = torch.zeros((torsion_n, atom_n), device=device, dtype=torch.bool)
        if group_tid.numel() > 0:
            membership[group_tid, group_index] = True
        moving_count = membership.sum(dim=-1).to(torch.float32)
        complex_count = torch.bincount(atom_batch_l, minlength=batch_size).to(torch.float32)
        fixed_count = complex_count[tb] - moving_count
        group_batch_ok = torch.ones((torsion_n,), device=device, dtype=torch.bool)
        if group_tid.numel() > 0:
            group_mismatch = _scatter_sum(
                (atom_batch_l[group_index] != tb[group_tid]).to(torch.float32),
                group_tid,
                torsion_n,
            )
            group_batch_ok = group_mismatch <= 0.0
        fragment_valid = (moving_count > 0) & (fixed_count > 0) & group_batch_ok
        all_valid = quad_valid & schema_valid & fragment_valid
        if self.strict_inputs and not bool(all_valid.all()):
            bad = torch.nonzero(~all_valid, as_tuple=False).view(-1)[:16].detach().cpu().tolist()
            raise RuntimeError(f"Torsion StateFlow V3 invalid quad/fragment contract for torsions={bad}")

        moving_h_sum = _scatter_sum(h[group_index], group_tid, torsion_n)
        complex_h_sum = _scatter_sum(h, atom_batch_l, batch_size)
        moving_h = moving_h_sum / moving_count[:, None].clamp_min(1.0)
        fixed_h = (complex_h_sum[tb] - moving_h_sum) / fixed_count[:, None].clamp_min(1.0)

        qi, qa, qb, qj = [safe_quads[:, k] for k in range(4)]
        a0 = safe_bonds[:, 0]
        a1 = safe_bonds[:, 1]
        axis = pos[a1] - pos[a0]
        axis_u = _unit(axis)
        axis_length = axis.norm(dim=-1)
        center = 0.5 * (pos[a0] + pos[a1])

        left = pos[qi] - pos[qa]
        right = pos[qj] - pos[qb]
        left_perp = left - (left * axis_u).sum(dim=-1, keepdim=True) * axis_u
        right_perp = right - (right * axis_u).sum(dim=-1, keepdim=True) * axis_u
        left_u = _unit(left_perp)
        right_u = _unit(right_perp)
        frame = torch.stack(
            [
                axis_length / 2.0,
                left.norm(dim=-1) / 2.0,
                right.norm(dim=-1) / 2.0,
                left_perp.norm(dim=-1) / 2.0,
                right_perp.norm(dim=-1) / 2.0,
                (left_u * right_u).sum(dim=-1).clamp(-1.0, 1.0),
                (axis_u * torch.cross(left_u, right_u, dim=-1)).sum(dim=-1).clamp(-1.0, 1.0),
            ],
            dim=-1,
        )

        time_f = time_t.to(device=device, dtype=torch.float32).view(-1)
        if self.strict_inputs:
            if not bool(torch.isfinite(pos).all() and torch.isfinite(h).all()):
                raise RuntimeError("Torsion StateFlow V3 strict mode requires finite pos_t and h_l")
            if not bool(torch.isfinite(h_pool).all() and torch.isfinite(g_ctx).all() and torch.isfinite(time_f).all()):
                raise RuntimeError("Torsion StateFlow V3 strict mode requires finite pooled context and time_t")
            if not bool(((time_f >= 0.0) & (time_f <= 1.0)).all()):
                raise RuntimeError("Torsion StateFlow V3 strict mode requires time_t in [0,1]")
        force_valid = torch.is_tensor(lig_atom_force) and tuple(lig_atom_force.shape) == tuple(pos.shape)
        if self.strict_inputs and not force_valid:
            raise RuntimeError(f"Torsion StateFlow V3 strict mode requires lig_atom_force [A,3], got={getattr(lig_atom_force, 'shape', None)}")
        force = lig_atom_force.to(device=device, dtype=torch.float32) if force_valid else pos.new_zeros(pos.shape)
        if self.strict_inputs and not bool(torch.isfinite(force).all()):
            raise RuntimeError("Torsion StateFlow V3 strict mode requires finite lig_atom_force")
        vector_valid = (
            torch.is_tensor(v_lig) and v_lig.ndim == 3
            and int(v_lig.shape[0]) == atom_n and int(v_lig.shape[1]) > 0
            and int(v_lig.shape[-1]) == 3
        )
        if self.strict_inputs and not vector_valid:
            raise RuntimeError(f"Torsion StateFlow V3 strict mode requires v_lig [A,C,3], got={getattr(v_lig, 'shape', None)}")
        vv_all = v_lig.to(device=device, dtype=torch.float32) if vector_valid else None
        if self.strict_inputs and not bool(torch.isfinite(vv_all).all()):
            raise RuntimeError("Torsion StateFlow V3 strict mode requires finite v_lig")
        geometry_rows: list[torch.Tensor] = []
        v_rows: list[torch.Tensor] = []
        for tid in range(torsion_n):
            same_lig = atom_batch_l == tb[tid]
            moving = membership[tid] & same_lig
            fixed = same_lig & ~moving
            pm = pos[moving]
            pf = pos[fixed]
            fm = force[moving]
            ff = force[fixed]
            cm = pm.mean(dim=0)
            cf = pf.mean(dim=0)
            rel_m = cm - center[tid]
            rel_f = cf - center[tid]
            m_perp = rel_m - (rel_m * axis_u[tid]).sum() * axis_u[tid]
            f_perp = rel_f - (rel_f * axis_u[tid]).sum() * axis_u[tid]
            rm = pm - pos[a0[tid]]
            rf = pf - pos[a0[tid]]
            rm_perp = rm - (rm * axis_u[tid]).sum(dim=-1, keepdim=True) * axis_u[tid]
            rf_perp = rf - (rf * axis_u[tid]).sum(dim=-1, keepdim=True) * axis_u[tid]
            fms = fm.sum(dim=0)
            ffs = ff.sum(dim=0)
            torque_m = (torch.cross(rm, fm, dim=-1) * axis_u[tid]).sum(dim=-1)
            torque_f = (torch.cross(rf, ff, dim=-1) * axis_u[tid]).sum(dim=-1)
            count_total = moving_count[tid] + fixed_count[tid]
            geometry_rows.append(torch.stack([
                moving_count[tid] / count_total.clamp_min(1.0),
                fixed_count[tid] / count_total.clamp_min(1.0),
                (rel_m * axis_u[tid]).sum() / 5.0,
                m_perp.norm() / 5.0,
                (rel_f * axis_u[tid]).sum() / 5.0,
                f_perp.norm() / 5.0,
                (_unit(m_perp.view(1, 3)) * _unit(f_perp.view(1, 3))).sum(),
                (axis_u[tid] * torch.cross(_unit(m_perp.view(1, 3))[0], _unit(f_perp.view(1, 3))[0], dim=-1)).sum(),
                rm_perp.norm(dim=-1).mean() / 5.0,
                rm_perp.square().sum(dim=-1).mean().sqrt() / 5.0,
                rf_perp.norm(dim=-1).mean() / 5.0,
                rf_perp.square().sum(dim=-1).mean().sqrt() / 5.0,
                fms.norm() / 10.0,
                ffs.norm() / 10.0,
                fm.mean(dim=0).norm(),
                ff.mean(dim=0).norm(),
                (fms * axis_u[tid]).sum() / 10.0,
                (ffs * axis_u[tid]).sum() / 10.0,
                torque_m.mean() if torque_m.numel() else pos.new_zeros(()),
                torque_m.sum() / 10.0,
                torque_f.mean() if torque_f.numel() else pos.new_zeros(()),
                (torque_m.mean() - torque_f.mean()) if torque_m.numel() and torque_f.numel() else pos.new_zeros(()),
            ]))
            if vv_all is not None:
                vm = vv_all[moving].mean(dim=0)
                vf = vv_all[fixed].mean(dim=0)
                v_rows.append(torch.stack([
                    vm.norm(dim=-1).mean(), vf.norm(dim=-1).mean(),
                    (vm * axis_u[tid]).sum(dim=-1).abs().mean(),
                    (vf * axis_u[tid]).sum(dim=-1).abs().mean(),
                ]))
            else:
                v_rows.append(pos.new_zeros((4,)))
        fragment_geometry = torch.stack(geometry_rows, dim=0)
        vector_geometry = torch.stack(v_rows, dim=0)

        phase_current = torch.stack(
            [fn(mult * phi_current) for mult in (1.0, 2.0, 3.0) for fn in (torch.sin, torch.cos)],
            dim=-1,
        )
        delta_seed = wrap_to_pi(phi_current - phi_seed)
        phase_seed = torch.stack([torch.sin(delta_seed), torch.cos(delta_seed)], dim=-1)
        static_scalar = (
            static_torsion_prior.to(device=device, dtype=torch.float32).view(-1)
            if torch.is_tensor(static_torsion_prior) and int(static_torsion_prior.numel()) == torsion_n
            else pos.new_zeros((torsion_n,))
        )
        if self.strict_inputs:
            if torch.is_tensor(static_torsion_prior) and int(static_torsion_prior.numel()) not in (0, torsion_n):
                raise RuntimeError(
                    f"Torsion StateFlow V3 static prior length mismatch: expected={torsion_n} got={int(static_torsion_prior.numel())}"
                )
            if not bool(torch.isfinite(static_scalar).all()):
                raise RuntimeError("Torsion StateFlow V3 strict mode requires finite torsion priors")
        scalar = torch.cat(
            [
                phase_current,
                phase_seed,
                frame,
                fragment_geometry,
                vector_geometry,
                time_f.view(-1, 1)[tb],
                static_scalar[:, None],
                # Retain the historical scalar slot so existing V3
                # state_encoder checkpoints keep the exact same input shape.
                pos.new_zeros((torsion_n, 1)),
                quad_valid.to(torch.float32)[:, None],
                seed_valid.to(torch.float32)[:, None],
            ],
            dim=-1,
        )
        if int(scalar.shape[-1]) != self._SCALAR_DIM:
            raise RuntimeError(f"Torsion StateFlow V3 scalar contract mismatch: expected={self._SCALAR_DIM} got={int(scalar.shape[-1])}")
        tokens = torch.cat(
            [h[qi], h[qa], h[qb], h[qj], moving_h, fixed_h, moving_h - fixed_h, h_pool[tb], g_ctx[tb]],
            dim=-1,
        )
        z = self.state_output_norm(self.state_encoder(self.state_input_norm(torch.cat([tokens, scalar], dim=-1))))

        src, dst, edge = build_torsion_pair_edges(
            centers=center,
            axes=axis_u,
            bonds=bonds,
            torsion_batch=tb,
            membership=membership,
            rbf_n=self.rbf_n,
            dense_limit=self.dense_torsion_limit,
            nearest_topk=self.nearest_topk,
        )
        for block in self.coupling_blocks:
            z = block(z, src, dst, edge, tb, batch_size)

        phase_residual = self.endpoint_head(z)
        q_current = torch.stack([torch.cos(phi_current), torch.sin(phi_current)], dim=-1)
        q_pred = F.normalize(q_current + phase_residual, dim=-1, eps=1e-8)
        endpoint_phase = torch.atan2(q_pred[:, 1], q_pred[:, 0])
        endpoint_delta = wrap_to_pi(endpoint_phase - phi_current)
        path_remaining = (1.0 - time_f[tb]).clamp_min(self.s_min)
        endpoint_velocity = (endpoint_delta / path_remaining).clamp(-self.max_torsion_rad, self.max_torsion_rad)
        direct_residual = torch.tanh(self.direct_head(z).view(-1)) * self.max_torsion_rad
        theta_dot = (endpoint_velocity + self.direct_residual_mix * direct_residual).clamp(
            -self.max_torsion_rad, self.max_torsion_rad
        )
        theta_dot = torch.where(all_valid, theta_dot, torch.zeros_like(theta_dot))
        state_sensitivity = endpoint_velocity.abs() + self.direct_residual_mix * direct_residual.abs()
        return TorsionStateFlowV3Output(
            theta_dot=theta_dot,
            phi_current=phi_current,
            phi_seed=phi_seed,
            endpoint_phase=endpoint_phase,
            endpoint_velocity=endpoint_velocity,
            direct_residual=direct_residual,
            quad_valid=all_valid,
            fragment_moving_count=moving_count,
            fragment_fixed_count=fixed_count,
            state_sensitivity_proxy=state_sensitivity,
            pair_edge_count=int(src.numel()),
        )
