"""Experimental, input-only joint geometry protocol; production O is unchanged.

All six learned action families remain available. Raw Gaussian proposals are
recorded before this deterministic map; the map has no probability density of
its own. Covalent convergence is checked. Angle/omega/contact terms are SOFT
restraints, not a chemical-safety or global-optimality guarantee.
"""
from dataclasses import dataclass, replace
import math
import time

import torch

from . import state as sm
from .contracts import DynamicV2Output

PROTOCOL = 'joint-rebased-covalent-angle-omega-contact-v1'


@dataclass(frozen=True)
class JointRepairConfig:
    protocol: str = PROTOCOL
    iterations: int = 12
    line_search_steps: int = 8
    correction_step_a: float = .05
    omega_flat_deg: float = 30.
    contact_allowance_a: float = .4
    contact_scale_a: float = .4
    bond_decode_tolerance_a: float = .002


@dataclass
class InputRestraints:
    """Prepared from apo/INPUT topology and pinned apo CDL, never holo.

    Angle indices and cosine bounds include every supported inter-residue
    restraint, not only the outliers in a native validation report. Bounds are
    chemical four-sigma intervals extended to include the actual apo value;
    this permits improvement without silently repairing the initial input.
    ``excluded_pairs`` contains authoritative bond/angle exclusions only.
    """
    angle_atoms: torch.Tensor
    cosine_low: torch.Tensor
    cosine_high: torch.Tensor
    cosine_sigma: torch.Tensor
    omega_atoms: torch.Tensor
    radii: torch.Tensor
    excluded_pairs: set
    provenance: dict

    def validate(self, batch):
        if self.provenance.get('conditioning') != 'apo_INPUT_only':
            raise ValueError('JOINT_RESTRAINT_PROVENANCE_NOT_INPUT_ONLY')
        if self.angle_atoms.ndim != 2 or self.angle_atoms.shape[1] != 3:
            raise ValueError('JOINT_ANGLE_INDEX_SHAPE')
        n = self.angle_atoms.shape[0]
        if any(x.shape != (n,) for x in
               [self.cosine_low, self.cosine_high, self.cosine_sigma]):
            raise ValueError('JOINT_ANGLE_PARAMETER_SHAPE')
        if not bool((self.cosine_sigma > 0).all()):
            raise ValueError('JOINT_ANGLE_SIGMA')
        if not bool((self.cosine_low <= self.cosine_high).all()):
            raise ValueError('JOINT_ANGLE_INTERVAL')
        np = batch['prot_atom_pos_apo'].shape[0]
        nl = batch['lig_atom_pos_seed'].shape[0]
        if self.radii.shape != (np + nl,) or not bool((self.radii > 0).all()):
            raise ValueError('JOINT_INPUT_RADII')
        if self.omega_atoms.ndim != 2 or self.omega_atoms.shape[1] != 4:
            raise ValueError('JOINT_OMEGA_INDEX_SHAPE')
        for indices in [self.angle_atoms, self.omega_atoms]:
            if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= np):
                raise ValueError('JOINT_PROTEIN_RESTRAINT_INDEX')


def prepare_input_restraints(batch, mapping, native_apo_angles, *, radii,
                             excluded_pairs, provenance):
    """Single identity-checked preparer for all real input qualification.

    The caller extracts pinned CDL from the immutable apo, not from generated
    or holo coordinates. Intra-residue geometry is rigid-fragment internal;
    every supported inter-residue restraint is explicitly retained here.
    """
    if provenance.get('conditioning') != 'apo_INPUT_only':
        raise ValueError('APO_ONLY_RESTRAINT_PREPARATION')
    keys=[(str(a).strip(),int(b),str(ic).strip(),str(n).strip())
          for a,b,ic,n in mapping['atom_keys']]
    lookup={k:i for i,k in enumerate(keys)}
    if len(lookup)!=len(keys) or len(keys)!=batch['prot_atom_pos_apo'].shape[0]:
        raise ValueError('INPUT_ATOM_IDENTITY_OR_ORDER')
    angles=[];low=[];high=[];sigma=[];seen=set()
    for row in native_apo_angles:
        atoms=[(str(a).strip(),int(b),str(ic).strip(),str(n).strip())
               for a,b,ic,n in zip(row['atoms_chain_id'],row['atoms_resseq'],
                                 row['atoms_icode'],row['atoms_name'])]
        if len(atoms)!=3 or len({v[:3] for v in atoms})<2:
            raise ValueError('EXPECTED_INTER_RESIDUE_APO_RESTRAINT')
        ids=[lookup[k] for k in atoms];identity=min(tuple(ids),tuple(reversed(ids)))
        if identity in seen:raise ValueError('DUPLICATE_CDL_RESTRAINT')
        seen.add(identity)
        target=float(row['target']);sd=float(row['sigma'])
        if not math.isfinite(target) or not math.isfinite(sd) or sd<=0:
            raise ValueError('APO_CDL_UNDEFINED_PARAMETER')
        actual=math.degrees(math.acos(float(_cosines(
            batch['prot_atom_pos_apo'].double(),torch.tensor([ids],device=batch['prot_atom_pos_apo'].device)).clamp(-1,1)[0])))
        lo=min(target-4*sd,actual);hi=max(target+4*sd,actual)
        if not 0<lo<=hi<180:raise ValueError('APO_CDL_DEGENERATE_RANGE')
        angles.append(ids);low.append(math.cos(math.radians(hi)));high.append(math.cos(math.radians(lo)))
        sigma.append(abs(math.cos(math.radians(target-sd))-math.cos(math.radians(target+sd)))/2)
    atom_res=batch['prot_atom_res_index'].long();byres={}
    for i,k in enumerate(keys):byres.setdefault(int(atom_res[i]),{})[k[-1]]=i
    quads=[]
    for a,b in batch['prot_peptide_atom_pair_index'].long().T.tolist():
        if keys[a][-1]!='C' or keys[b][-1]!='N':
            raise ValueError('AUTHORITATIVE_PEPTIDE_DIRECTION_UNSUPPORTED')
        left,right=int(atom_res[a]),int(atom_res[b])
        if 'CA' not in byres[left] or 'CA' not in byres[right]:
            raise ValueError('MISSING_CA_NOT_FABRICATED')
        quad=[byres[left]['CA'],a,b,byres[right]['CA']];quads.append(quad)
        for triple in [quad[:3],quad[1:]]:
            if min(tuple(triple),tuple(reversed(triple))) not in seen:
                raise ValueError('FULL_PEPTIDE_ANGLE_COVERAGE_MISSING')
    # Non-peptide encoded crosslinks must have CCTBX-supported adjoining
    # angles too. Unsupported chemistry is an explicit preparation failure.
    bonds=batch['prot_atom_bond_index'].long().detach().cpu().T.tolist()
    adjacency={}
    for a,b in bonds:adjacency.setdefault(a,set()).add(b);adjacency.setdefault(b,set()).add(a)
    for a,b in sm._frame_constraint_atom_pairs(batch).detach().cpu().T.tolist():
        for x,y in [(a,b),(b,a)]:
            for z in adjacency.get(x,set())-{y}:
                if min((z,x,y),(y,x,z)) not in seen:
                    raise ValueError('CROSSLINK_ANGLE_UNSUPPORTED:'+str((z,x,y)))
    result=InputRestraints(torch.tensor(angles,dtype=torch.long).reshape(-1,3),
         torch.tensor(low),torch.tensor(high),torch.tensor(sigma),
         torch.tensor(quads,dtype=torch.long).reshape(-1,4),torch.as_tensor(radii).clone(),
         {tuple(sorted(map(int,v))) for v in excluded_pairs},dict(provenance))
    result.validate(batch)
    return result


def _cosines(xyz, triples):
    p = xyz[triples]
    a, b = p[:, 0] - p[:, 1], p[:, 2] - p[:, 1]
    return (a*b).sum(-1) / (a.norm(dim=-1)*b.norm(dim=-1)).clamp_min(1e-12)


def _omega_sine(xyz, quads):
    p = xyz[quads]
    a, b, c = p[:, 1]-p[:, 0], p[:, 2]-p[:, 1], p[:, 3]-p[:, 2]
    n, m = torch.linalg.cross(a, b), torch.linalg.cross(b, c)
    return (torch.linalg.cross(n, m)*b).sum(-1) / (
        n.norm(dim=-1)*m.norm(dim=-1)*b.norm(dim=-1)).clamp_min(1e-12)


def _decode(batch, state):
    ligand, protein = sm.decode_state_coordinates(
        batch, lig_translation=state.lig_translation,
        lig_rotation=state.lig_rotation, lig_torsion=state.lig_torsion,
        prot_frame_translation=state.prot_frame_translation,
        prot_frame_rotation=state.prot_frame_rotation, prot_chi=state.prot_chi)
    return replace(state, lig_atom_pos=ligand, prot_atom_pos=protein)


def physical_proposal(batch, state, velocity, dt):
    """Lie-Euler increments start from physical frames, not old raw backlog."""
    step = torch.as_tensor(dt, device=state.t.device, dtype=state.t.dtype).expand_as(state.t)
    frame_dt = step[batch['res_batch'].long()][:, None]
    chi_dt = step[batch['chi_batch'].long()]
    ptr = batch['lig_torsion_ptr'].long()
    tor_dt = torch.repeat_interleave(step, ptr[1:] - ptr[:-1])
    mask = batch['prot_res_frame_action_valid'].bool()[:, None]
    tr = state.prot_frame_translation + frame_dt*torch.where(
        mask, velocity.prot_frame_translation_velocity, 0.)
    rot = sm.so3_log(sm.so3_exp(frame_dt*torch.where(
        mask, velocity.prot_frame_rotation_velocity, 0.)) @ sm.so3_exp(state.prot_frame_rotation))
    chi = state.prot_chi + chi_dt*torch.where(
        batch['prot_chi_action_valid'].bool(), velocity.prot_chi_velocity, 0.)
    tor = state.lig_torsion + tor_dt*torch.where(
        batch['lig_torsion_action_valid'].bool(), velocity.lig_torsion_velocity, 0.)
    return _decode(batch, replace(state,
        t=(state.t+step).clamp_max(1),
        lig_translation=state.lig_translation+step[:, None]*velocity.lig_translation_velocity,
        lig_rotation=sm.so3_exp(step[:, None]*velocity.lig_rotation_velocity) @ state.lig_rotation,
        lig_torsion=tor, prot_chi=chi,
        prot_frame_translation=tr, prot_frame_rotation=rot,
        prot_frame_translation_raw=tr, prot_frame_rotation_raw=rot))


class JointProjector:
    """Projected local descent with one joint objective and original bond solve.

    Non-action frame-valid residues are deterministic dependent coordinates,
    as in O. They are not additional policy actions. No receptor region is
    frozen as a shortcut. Each trial rechecks contacts after coordinate decode.
    """
    def __init__(self, batch, restraints, q0, config=JointRepairConfig(), *, decoder=None):
        restraints.validate(batch)
        if config.protocol != PROTOCOL or config.iterations < 1:
            raise ValueError('JOINT_PROTOCOL_CONFIG')
        if batch['res_ptr'].numel() != 2:
            raise ValueError('JOINT_PROTOCOL_REQUIRES_ONE_COMPLETE_COMPLEX')
        self.batch, self.restraints, self.q0, self.config = batch, restraints, q0, config
        self.decoder=decoder
        zero = torch.zeros_like(batch['prot_res_frame_apo_t'])
        points, _, _ = sm._frame_constraint_points(batch, zero, zero)
        self.lengths = (points[1]-points[0]).norm(dim=-1)
        self.movable = batch['prot_res_frame_input_valid'].bool()
        self.np = batch['prot_atom_pos_apo'].shape[0]
        self.reference_xyz = torch.cat([q0.prot_atom_pos, q0.lig_atom_pos]).detach()
        # Fixed INPUT/q0 class denominators. Averaging over current nearby
        # pairs would dilute risk merely by adding harmless neighbours.
        from scipy.spatial import cKDTree
        ref=self.reference_xyz.detach().cpu().double()
        radii=restraints.radii.detach().cpu().double()
        pairs=cKDTree(ref.numpy()).query_pairs(2*float(radii.max()),output_type='ndarray')
        counts=[0,0,0]
        for a,b in pairs:
            a,b=int(a),int(b)
            if (a,b) in restraints.excluded_pairs:continue
            if float(radii[a]+radii[b]-(ref[a]-ref[b]).norm())>config.contact_allowance_a:
                counts[0 if b<self.np else 2 if a>=self.np else 1]+=1
        self.contact_denominator=[max(1,n) for n in counts]
        self.omega_allowance = torch.maximum(
            _omega_sine(batch['prot_atom_pos_apo'], restraints.omega_atoms.to(zero.device)).abs(),
            zero.new_full((len(restraints.omega_atoms),), math.sin(math.radians(config.omega_flat_deg))))
        self.last = None
        self.profile = dict(contact_tree_seconds=0.,contact_evaluations=0,
                            covalent_seconds=0.,covalent_calls=0,decode_seconds=0.)

    def _covalent(self, state):
        # Do not re-complete from independent/raw frames: that would discard
        # the previous legal dependent state and destroy the zero-action map.
        began=time.perf_counter()
        tr, rot = sm._project_frames(self.batch, state.prot_frame_translation,
                                     state.prot_frame_rotation, self.lengths, self.movable)
        self.profile['covalent_seconds']+=time.perf_counter()-began;self.profile['covalent_calls']+=1
        began=time.perf_counter()
        result=self._decode(replace(state, prot_frame_translation=tr, prot_frame_rotation=rot))
        self.profile['decode_seconds']+=time.perf_counter()-began
        return result

    def _decode(self,state):
        if self.decoder is None:return _decode(self.batch,state)
        ligand,protein=self.decoder(state)
        return replace(state,lig_atom_pos=ligand,prot_atom_pos=protein)

    def _contacts(self, xyz):
        from scipy.spatial import cKDTree
        began=time.perf_counter()
        radius = self.restraints.radii.to(xyz)
        raw = cKDTree(xyz.detach().cpu().double().numpy()).query_pairs(
            2*float(radius.max()), output_type='ndarray')
        pairs = [(int(a), int(b)) for a, b in raw
                 if (int(a), int(b)) not in self.restraints.excluded_pairs]
        self.profile['contact_tree_seconds']+=time.perf_counter()-began
        self.profile['contact_evaluations']+=1
        if not pairs:
            return [xyz.sum()*0.]*3
        ids = torch.tensor(pairs, device=xyz.device, dtype=torch.long).T
        dist = (xyz[ids[0]]-xyz[ids[1]]).norm(dim=-1)
        ref = self.reference_xyz.to(xyz)
        reference_dist = (ref[ids[0]]-ref[ids[1]]).norm(dim=-1)
        allowed = torch.relu(radius[ids[0]]+radius[ids[1]]-reference_dist-
                             self.config.contact_allowance_a)
        excess = torch.relu(torch.relu(radius[ids[0]]+radius[ids[1]]-dist-
                                       self.config.contact_allowance_a)-allowed)
        masks = [ids[1] < self.np, (ids[0] < self.np) & (ids[1] >= self.np),
                 ids[0] >= self.np]
        # PP/PL/LL remain separate; fixed 3-tail denominator, not selected K.
        result = []
        for class_index,mask in enumerate(masks):
            v = excess[mask]/self.config.contact_scale_a
            result.append(.5*v.square().sum()/self.contact_denominator[class_index]+
                          .5*v.square().topk(min(3, v.numel())).values.sum()/3
                          if v.numel() else xyz.sum()*0.)
        return result

    def energy(self, state, anchor):
        r = self.restraints
        cos = _cosines(state.prot_atom_pos, r.angle_atoms.to(state.t.device))
        angle = (torch.relu(r.cosine_low.to(cos)-cos)+
                 torch.relu(cos-r.cosine_high.to(cos)))/r.cosine_sigma.to(cos)
        omega = torch.relu(_omega_sine(state.prot_atom_pos,
                            r.omega_atoms.to(state.t.device)).abs()-self.omega_allowance.to(cos))
        # sin(omega) treats native cis and trans symmetrically; no forced trans.
        contact = self._contacts(torch.cat([state.prot_atom_pos, state.lig_atom_pos]))
        finite_mean = lambda v: v.square().mean() if v.numel() else cos.sum()*0.
        movement = .25*((state.prot_atom_pos-anchor.prot_atom_pos).square().sum(-1).mean()+
                         (state.lig_atom_pos-anchor.lig_atom_pos).square().sum(-1).mean())
        geometry = finite_mean(angle)+finite_mean(omega)
        collision = sum(w*x for w, x in zip([.4, .4, .2], contact))
        return movement+geometry+collision, dict(movement=movement, angle=finite_mean(angle),
             omega=finite_mean(omega), PP=contact[0], PL=contact[1], LL=contact[2])

    def _perturb(self, state, delta, alpha=1.):
        ft, fr, chi, lt, lr, tor = delta
        return replace(state,
            prot_frame_translation=state.prot_frame_translation+alpha*ft*self.movable[:, None],
            prot_frame_rotation=sm.so3_log(sm.so3_exp(alpha*fr*self.movable[:, None]) @
                                          sm.so3_exp(state.prot_frame_rotation)),
            prot_chi=state.prot_chi+alpha*chi*self.batch['prot_chi_action_valid'],
            lig_translation=state.lig_translation+alpha*lt,
            lig_rotation=sm.so3_exp(alpha*lr) @ state.lig_rotation,
            lig_torsion=state.lig_torsion+alpha*tor*self.batch['lig_torsion_action_valid'])

    def __call__(self, proposal):
        from .rl_policy import detach_state
        anchor = detach_state(proposal)
        current = self._covalent(anchor)
        history = []
        with torch.enable_grad():
            for iteration in range(self.config.iterations):
                shapes = [current.prot_frame_translation, current.prot_frame_rotation,
                          current.prot_chi, current.lig_translation,
                          sm.so3_log(current.lig_rotation), current.lig_torsion]
                delta = [torch.zeros_like(v, requires_grad=True) for v in shapes]
                value, detail = self.energy(self._decode(self._perturb(current, delta)), anchor)
                if not bool(torch.isfinite(value)):
                    raise FloatingPointError('JOINT_NONFINITE_OBJECTIVE')
                grads = torch.autograd.grad(value, delta, allow_unused=True)
                direction = [-g.detach() if g is not None else torch.zeros_like(v)
                             for g, v in zip(grads, shapes)]
                norm = math.sqrt(sum(float(v.double().square().sum()) for v in direction))
                history.append(dict(iteration=iteration, objective=float(value.detach()),
                                    **{k:float(v.detach()) for k,v in detail.items()}))
                if norm < 1e-10:
                    break
                alpha = min(1., self.config.correction_step_a/norm)
                accepted = False
                for _ in range(self.config.line_search_steps):
                    candidate = self._covalent(self._perturb(current, direction, alpha))
                    next_value = self.energy(candidate, anchor)[0]
                    if bool(torch.isfinite(next_value)) and float(next_value) < float(value.detach())-1e-12:
                        current = detach_state(candidate); accepted = True; break
                    alpha *= .5
                if not accepted:
                    break
        for xyz in [current.prot_atom_pos, current.lig_atom_pos]:
            if not bool(torch.isfinite(xyz).all()):
                raise FloatingPointError('JOINT_NONFINITE_PHYSICAL_STATE')
        bonds = self.batch['prot_atom_bond_index'].long()
        actual = (current.prot_atom_pos[bonds[0]]-current.prot_atom_pos[bonds[1]]).norm(dim=-1)
        apo = self.batch['prot_atom_pos_apo']
        original = (apo[bonds[0]]-apo[bonds[1]]).norm(dim=-1)
        residual = float((actual-original).abs().max()) if bonds.numel() else 0.
        if residual > self.config.bond_decode_tolerance_a:
            raise RuntimeError('JOINT_DECODE_COVALENT_OR_CHI_INCOMPATIBILITY:'+str(residual))
        self.last = dict(protocol=PROTOCOL, history=history, decoded_bond_residual_a=residual,
                         profile=dict(self.profile),max_iterations=self.config.iterations,
                         termination='iteration_cap' if len(history)==self.config.iterations else 'stationary_or_line_search',
                         soft_angle_contact_optimum_guaranteed=False, chemical_safety_guaranteed=False)
        return replace(current, prot_frame_translation_raw=anchor.prot_frame_translation_raw,
                       prot_frame_rotation_raw=anchor.prot_frame_rotation_raw)


def integrate_joint(batch, state, velocity, dt, projector):
    """One shared transition for stochastic, zero-noise and teacher checks."""
    if float(torch.as_tensor(dt).abs().max()) == 0:
        return state
    active = [getattr(velocity, h+'_velocity') for h in
              ['lig_translation','lig_rotation','lig_torsion','prot_frame_translation',
               'prot_frame_rotation','prot_chi']]
    if all(not bool(v.detach().ne(0).any()) for v in active):
        return replace(state, t=(state.t+dt).clamp_max(1))
    return projector(physical_proposal(batch, state, velocity, dt))


def proposal_step_teacher(batch, current, next_proposal, dt):
    """Raw preimage velocity for a dt-matched, shared projected transition.

    A SOFT retraction need not be idempotent. Regressing the chord between two
    post-projection nodes and projecting it again would change the teacher.
    Instead store the target raw proposal and use its exact left-SO(3) chord
    from the current physical state. The target endpoint is obtained by ONE
    call to the same projector, not by treating projected speed as raw speed.
    The caller retains original authoritative supervision/action masks and
    checks inactive proposals; no target/holo values enter the projector.
    """
    step = torch.as_tensor(dt, device=current.t.device, dtype=current.t.dtype).expand_as(current.t)
    if not bool((step > 0).all()):
        raise ValueError('JOINT_TEACHER_POSITIVE_DT')
    f = step[batch['res_batch'].long()][:, None]
    chi = step[batch['chi_batch'].long()]
    ptr = batch['lig_torsion_ptr'].long(); tor = torch.repeat_interleave(step, ptr[1:]-ptr[:-1])
    frame_mask = batch['prot_res_frame_action_valid'].bool()
    inactive_tr = next_proposal.prot_frame_translation[~frame_mask]-current.prot_frame_translation[~frame_mask]
    inactive_rot = sm.so3_log(sm.so3_exp(next_proposal.prot_frame_rotation[~frame_mask]) @
                             sm.so3_exp(current.prot_frame_rotation[~frame_mask]).transpose(-1,-2))
    if any(v.numel() and float(v.detach().abs().max()) > 1e-6 for v in [inactive_tr, inactive_rot]):
        raise ValueError('JOINT_TEACHER_REQUESTS_NONACTION_FRAME_CHANGE')
    for key, mask in [('lig_torsion', batch['lig_torsion_action_valid'].bool()),
                      ('prot_chi', batch['prot_chi_action_valid'].bool())]:
        difference = (getattr(next_proposal,key)-getattr(current,key))[~mask]
        if difference.numel() and float(difference.detach().abs().max()) > 1e-6:
            raise ValueError('JOINT_TEACHER_REQUESTS_NONACTION_TORSION_CHANGE:'+key)
    return DynamicV2Output(
        lig_translation_velocity=(next_proposal.lig_translation-current.lig_translation)/step[:,None],
        lig_rotation_velocity=sm.so3_log(next_proposal.lig_rotation @ current.lig_rotation.transpose(-1,-2))/step[:,None],
        lig_torsion_velocity=(next_proposal.lig_torsion-current.lig_torsion)/tor,
        prot_frame_translation_velocity=(next_proposal.prot_frame_translation-current.prot_frame_translation)/f,
        prot_frame_rotation_velocity=sm.so3_log(sm.so3_exp(next_proposal.prot_frame_rotation) @
                            sm.so3_exp(current.prot_frame_rotation).transpose(-1,-2))/f,
        prot_chi_velocity=(next_proposal.prot_chi-current.prot_chi)/chi)
