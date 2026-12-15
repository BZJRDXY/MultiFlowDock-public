from __future__ import annotations
import re, sys, types, json
from pathlib import Path
import torch
import torch.nn as nn
import yaml

class Irrep:
    def __init__(self,l:int,p:int): self.l=l; self.p=p

class Irreps:
    def __init__(self,s):
        if isinstance(s, Irreps): self.terms=list(s.terms); return
        self.terms=[]
        if isinstance(s,(list,tuple)):
            # only used for l list in spherical_harmonics, not constructor here
            for l in s: self.terms.append((1,Irrep(int(l), 1 if int(l)%2==0 else -1)))
            return
        for part in str(s).split('+'):
            part=part.strip()
            if not part: continue
            m=re.fullmatch(r'(?:(\d+)x)?(\d+)([eo])',part)
            if not m: raise ValueError(f'cannot parse irreps {part!r}')
            mul=int(m.group(1) or 1); l=int(m.group(2)); p=1 if m.group(3)=='e' else -1
            self.terms.append((mul,Irrep(l,p)))
    @staticmethod
    def spherical_harmonics(lmax):
        return Irreps(' + '.join(f'1x{l}{"e" if l%2==0 else "o"}' for l in range(int(lmax)+1)))
    @property
    def dim(self): return sum(m*(2*ir.l+1) for m,ir in self.terms)

class FullyConnectedTensorProduct(nn.Module):
    def __init__(self, irreps_in, irreps_sh, irreps_out, shared_weights=False, **kwargs):
        super().__init__()
        a=Irreps(irreps_in); b=Irreps(irreps_sh); c=Irreps(irreps_out)
        n=0
        for ma,ia in a.terms:
            for mb,ib in b.terms:
                for mc,ic in c.terms:
                    if abs(ia.l-ib.l) <= ic.l <= ia.l+ib.l and ia.p*ib.p==ic.p:
                        n += ma*mb*mc
        self.weight_numel=int(n)
    def forward(self,*args,**kwargs):
        raise RuntimeError('construction-only e3nn stub')

def spherical_harmonics(*args,**kwargs):
    raise RuntimeError('construction-only e3nn stub')

o3=types.ModuleType('e3nn.o3')
o3.Irreps=Irreps
o3.FullyConnectedTensorProduct=FullyConnectedTensorProduct
o3.spherical_harmonics=spherical_harmonics
e3nn=types.ModuleType('e3nn'); e3nn.o3=o3
sys.modules['e3nn']=e3nn; sys.modules['e3nn.o3']=o3

ROOT=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(ROOT))
from multiflowdock.models.se3torsion_field import SE3TorsionFieldConfig, SE3TorsionField

cfg_yaml=yaml.safe_load((ROOT/'configs/train_coflowdock_apo2mol.yaml').read_text())
# deterministic fixed manifest dimensions; hyperparameters come from active base YAML.
manifest={
 'manifest_id':'remove_lowrank_v1',
 'atom_feat_dim':7,
 'anchor_feat_dim':6,
 'res_feat_dim':5,
 'prot_atom_feat_dim':5,
}
kwargs={
 'atom_feat_dim':manifest['atom_feat_dim'],
 'anchor_feat_dim':manifest['anchor_feat_dim'],
 'res_feat_dim':manifest['res_feat_dim'],
 'prot_atom_feat_dim':manifest['prot_atom_feat_dim'],
}
# trainer mapping for field_* aliases
aliases={
 'hidden':'field_hidden','time_dim':'field_time_dim','n_message_steps':'field_n_message_steps',
 'k_nearest_anchors':'field_k_nearest_anchors','k_la_min':'field_k_la_min','k_la_max':'field_k_la_max',
 'k_lr_min':'field_k_lr_min','k_lr_max':'field_k_lr_max','anchor_anchor_k':'field_anchor_anchor_k',
 'belief_use_ligand':'field_belief_use_ligand','belief_use_ligand_attention':'field_belief_use_ligand_attention',
 'belief_use_ligand_geom':'field_belief_use_ligand_geom','ligand_to_anchor_k':'field_ligand_to_anchor_k',
 'ligand_to_anchor_nl_start':'field_ligand_to_anchor_nl_start','ligand_to_anchor_nl_end':'field_ligand_to_anchor_nl_end',
 'ligand_to_anchor_scale':'field_ligand_to_anchor_scale','ligand_to_residue_k':'field_ligand_to_residue_k',
 'ligand_to_residue_nl_start':'field_ligand_to_residue_nl_start','ligand_to_residue_nl_end':'field_ligand_to_residue_nl_end',
 'ligand_to_residue_scale':'field_ligand_to_residue_scale',
}
fields=SE3TorsionFieldConfig.__dataclass_fields__
for name in fields:
    if name in kwargs: continue
    src=aliases.get(name,name)
    if src in cfg_yaml: kwargs[name]=cfg_yaml[src]
model=SE3TorsionField(SE3TorsionFieldConfig(**kwargs))
state=model.state_dict()
report={
 'manifest':manifest,
 'config_file':'configs/train_coflowdock_apo2mol.yaml',
 'parameter_numel':sum(p.numel() for p in model.parameters()),
 'trainable_parameter_numel':sum(p.numel() for p in model.parameters() if p.requires_grad),
 'state_dict_key_count':len(state),
 'state_dict_tensor_numel':sum(v.numel() for v in state.values() if torch.is_tensor(v)),
 'lowrank_parameter_numel':sum(p.numel() for n,p in model.named_parameters() if 'lowrank' in n),
 'lowrank_state_dict_keys':[k for k in state if 'lowrank' in k],
}
print(json.dumps(report,indent=2,sort_keys=True))

