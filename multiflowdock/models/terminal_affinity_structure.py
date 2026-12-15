"""Structure-conditioned affinity with frozen Static context and no sigma.

Measured holo and generated terminal complexes use the same coordinate interface.
The legacy sparse pair backbone is reused; local atom encoding is independent of
Static priors. Ligand internal geometry has no seed/reference-coordinate input.
"""
from dataclasses import replace

import torch
from torch import nn
import torch.nn.functional as F

from .static_trunk_blocks import scatter_mean, scatter_sum
from .terminal_affinity_scorer import (
    TerminalAffinityScorerConfig, TerminalAffinityValueScorer, _MLP,
    _rbf, _dihedral_angle,
)

SCHEMA = 'coflowdock_terminal_affinity_structure_v3'


class TerminalAffinityStructureScorer(TerminalAffinityValueScorer):
    def __init__(self, cfg=None, *, structure_hidden=1152):
        cfg = replace(cfg or TerminalAffinityScorerConfig(), predict_sigma=False)
        super().__init__(cfg)
        self.structure_hidden = int(structure_hidden)
        # Internal geometry replaces the former seed deformation teacher.
        n = int(cfg.ligand_torsion_rbf_n)
        self.bond_strain_encoder = _MLP(n+2+int(cfg.ligand_bond_attr_dim),
            int(cfg.ligand_strain_hidden), int(cfg.ligand_strain_dim), depth=3,
            dropout=float(cfg.dropout))
        self.torsion_strain_encoder = _MLP(n+2, int(cfg.ligand_strain_hidden),
            int(cfg.ligand_strain_dim), depth=3, dropout=float(cfg.dropout))
        # Per-atom chemistry/distance tokens and invariant directional summaries
        # are enriched before explicit fusion with the frozen Static pair prior.
        width = int(cfg.atom_site_dim)+int(cfg.local_eq_channels)+12
        self.structure_encoder = _MLP(width, self.structure_hidden,
            int(cfg.atom_site_dim), depth=4, dropout=float(cfg.dropout))
        self.structure_scale = nn.Parameter(torch.tensor([0.1]))
        self.sigma_head = None
        self.atom_site_vectorized = False

    def _readout(self, body):
        return {'p_affinity': self.value_head(body).view(-1),
                'affinity_type_logits': self.type_head(body)}

    def load_compatible(self, checkpoint):
        source = checkpoint['scorer']
        own = self.state_dict()
        # Shape alone is insufficient: these channels changed scientific meaning.
        reset = ('bond_strain_encoder.', 'torsion_strain_encoder.',
            'strain_atom_proj.', 'strain_pair_proj.', 'strain_global_proj.',
            'strain_atom_scale', 'strain_pair_scale', 'atom_site_encoder.',
            'atom_site_attn.', 'local_eq_coeff.', 'structure_encoder.',
            'structure_scale')
        copied = []
        for key, value in own.items():
            if key.startswith(reset):
                continue
            if key not in source or source[key].shape != value.shape:
                raise ValueError('AFFINITY_MIGRATION_INCOMPATIBLE:'+key)
            if not torch.isfinite(source[key]).all():
                raise ValueError('AFFINITY_MIGRATION_NONFINITE:'+key)
            own[key] = source[key].clone()
            copied.append(key)
        # Preserve the trained readout except columns whose meaning changed from
        # seed deformation to absolute internal geometry. Do not restart a useful
        # pAffinity calibration just because a new structure branch was added.
        h, z = int(self.cfg.single_dim), int(self.cfg.pair_dim)
        internal = slice(5*z+3*h,5*z+4*h)
        scalar = slice(self.global_dim-8,self.global_dim)
        for cols in (internal,scalar):
            own['value_body.1.weight'][:,cols]=0
            own['value_body.0.weight'][cols]=1
            own['value_body.0.bias'][cols]=0
        self.load_state_dict(own, strict=True)
        return dict(source_step=checkpoint.get('global_step'),
            copied_keys=copied, initialized_keys=[k for k in own if k not in copied],
            removed_keys=[k for k in source if k not in own],
            partially_reset_keys=['value_body.1.weight','value_body.0.weight','value_body.0.bias'],
            optimizer_restored=False, schema=SCHEMA)

    def _ligand_strain_features(self, candidate_lig_pos, atom_batch, *,
            lig_atom_pos_seed=None, lig_bond_edge_index=None,
            lig_bond_edge_attr=None, torsion_dihedral_quads=None):
        """Absolute bond/angle/torsion geometry; the seed is deliberately unused."""
        pos = candidate_lig_pos.float()
        batch = atom_batch.long()
        nb = int(batch.max())+1
        na = len(pos)
        dim = int(self.cfg.ligand_strain_dim)
        features = pos.new_zeros((na, dim))
        stats = pos.new_zeros((nb, 8))
        edges = lig_bond_edge_index
        if not torch.is_tensor(edges) or edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError('AFFINITY_BOND_TOPOLOGY_REQUIRED')
        edges = edges.to(device=pos.device, dtype=torch.long)
        if edges.numel():
            if (edges < 0).any() or (edges >= na).any():
                raise ValueError('AFFINITY_BOND_INDEX_INVALID')
            u, v = edges
            if (batch[u] != batch[v]).any():
                raise ValueError('AFFINITY_CROSS_COMPLEX_BOND')
            delta = pos[v]-pos[u]
            length = delta.norm(dim=-1)
            direction = scatter_mean(F.normalize(delta, dim=-1), u, na).norm(dim=-1)
            attr = self._fixed_width_feature(lig_bond_edge_attr,
                int(self.cfg.ligand_bond_attr_dim), pos, len(u))
            bond = torch.cat([_rbf(length, n=int(self.cfg.ligand_torsion_rbf_n),
                dmax=4.), length[:, None], direction[u, None], attr], -1)
            features = features + scatter_mean(self.bond_strain_encoder(bond), u, na)
            stats[:, 0] = scatter_mean(length[:, None], batch[u], nb).view(-1)
            stats[:, 1] = scatter_mean(length.square()[:, None], batch[u], nb).view(-1).sqrt()
            # Norm of a sum of unit bond vectors captures local bond-angle shape.
            stats[:, 2] = scatter_mean(direction[:, None], batch, nb).view(-1)
            stats[:, 3] = torch.log1p(scatter_sum(torch.ones_like(length)[:, None], batch[u], nb).view(-1))
        q = torsion_dihedral_quads
        if torch.is_tensor(q) and q.numel():
            q = q.to(device=pos.device, dtype=torch.long).reshape(-1, 4)
            q = q[((q >= 0) & (q < na)).all(-1)]
            if len(q):
                if (batch[q] != batch[q[:, :1]]).any():
                    raise ValueError('AFFINITY_CROSS_COMPLEX_TORSION')
                angle = _dihedral_angle(pos, q)
                centers = torch.linspace(-torch.pi, torch.pi,
                    int(self.cfg.ligand_torsion_rbf_n)+1, device=pos.device)[:-1]
                periodic = torch.exp(4.*(torch.cos(angle[:, None]-centers)-1.))
                token = torch.cat([periodic, angle.sin()[:, None], angle.cos()[:, None]], -1)
                h = self.torsion_strain_encoder(token)
                features = features + scatter_mean(h.repeat_interleave(4, 0), q.reshape(-1), na)
                qb = batch[q[:, 0]]
                stats[:, 4] = scatter_mean(angle.sin()[:, None], qb, nb).view(-1)
                stats[:, 5] = scatter_mean(angle.cos()[:, None], qb, nb).view(-1)
                stats[:, 6] = torch.log1p(scatter_sum(torch.ones_like(angle)[:, None], qb, nb).view(-1))
        stats[:, 7] = torch.log1p(scatter_sum(pos.new_ones((na, 1)), batch, nb).view(-1))
        return features.to(candidate_lig_pos.dtype), stats.to(candidate_lig_pos.dtype)

    def _atom_site_features(self, edge_lig, edge_res, candidate_lig_pos, **kwargs):
        # Atom geometry/chemistry is encoded without contact/distance predictions.
        kwargs['edge_prior_summary'] = None
        if self.atom_site_vectorized:
            from .affinity_atom_site_packed import packed_atom_site_features
            stats, atom, directional = packed_atom_site_features(
                self, edge_lig, edge_res, candidate_lig_pos, **kwargs)
        else:
            stats, atom, directional = super()._atom_site_features(
                edge_lig, edge_res, candidate_lig_pos, **kwargs)
        extra = self.structure_encoder(torch.cat([atom, directional[:, atom.shape[-1]:], stats], -1))
        mask = stats[:, 10:11]
        atom = atom + self.structure_scale * extra * mask
        directional = torch.cat([atom, directional[:, atom.shape[-1]:]], -1)
        return stats, atom, directional

    def forward(self, **kwargs):
        for name in ('candidate_prot_atom_pos', 'prot_atom_res_index',
                     'prot_atom_valid', 'prot_atom_feat', 'candidate_res_valid'):
            if not torch.is_tensor(kwargs.get(name)):
                raise ValueError('AFFINITY_STRUCTURE_REQUIRED:'+name)
        out = super().forward(**kwargs)
        if 'aux' in out:
            out['aux'].pop('ligand_deformation_used', None)
            out['aux'].pop('torsion_quad_used', None)
            out['aux']['absolute_ligand_geometry_used'] = torch.ones_like(out['aux']['n_edges'])
            out['aux']['structure_encoder_used'] = torch.ones_like(out['aux']['n_edges'])
        return out


def structure_affinity_loss(out, target, type_class_id, *, w_type=.03):
    pred = out['p_affinity'].float()
    target = target.to(pred.device, dtype=torch.float32)
    value = F.smooth_l1_loss(pred, target, beta=1.)
    cls = (type_class_id.to(pred.device) == 2).long()
    type_loss = F.cross_entropy(out['affinity_type_logits'].float(), cls)
    error = pred.detach()-target
    return value+w_type*type_loss, dict(loss_value=float(value.detach()),
        loss_type=float(type_loss.detach()), mae=float(error.abs().mean()),
        mse=float(error.square().mean()),
        type_acc=float((out['affinity_type_logits'].argmax(-1)==cls).float().mean()))
