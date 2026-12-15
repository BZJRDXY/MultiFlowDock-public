"""Shared physical path proxies, with identity-level persistent/re-damage.

Frozen apo-CDL length/angle proxies are not current-state official criteria.
Omega planarity uses the mature MolProbity cis/trans/twisted angular regions;
cis identity itself remains a terminal native comparison, not a path ban.
All0..20 states and all20 physical transitions are retained by callers.
"""
import collections
import math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from joint_trajectory_reward import risk_summary
from reward_qualification_measurements import Measurements,read


class ContactHistory:
    """Separate first/persistent contacts from a witnessed decrease/rebound."""
    def __init__(self, initial, epsilon=.002):
        self.minimum=dict(initial);self.peak=dict(initial);self.repaired=set();self.previous=dict(initial);self.epsilon=epsilon

    def describe(self, contacts, holo):
        result={}
        for pair,value in contacts.items():
            above_min=max(0.,value-max(self.minimum.get(pair,0.),holo.get(pair,0.))-self.epsilon)
            result[pair]=dict(above_historical_min=above_min,
                redamage=above_min if pair in self.repaired else 0.,
                first_appearance=pair not in self.peak,persistent=pair in self.previous)
        return result

    def update(self, contacts):
        for pair in self.peak.keys() | contacts.keys():
            value=contacts.get(pair,0.)
            if pair not in self.peak:
                self.peak[pair]=value;self.minimum[pair]=value
            else:
                if value<self.peak[pair]-self.epsilon:self.repaired.add(pair)
                self.minimum[pair]=min(self.minimum[pair],value)
                self.peak[pair]=max(self.peak[pair],value)
        self.previous=dict(contacts)


def omega_degrees(points):
    q=np.asarray(points,dtype=float);axis=q[:,2]-q[:,1];norm=np.linalg.norm(axis,axis=1)
    if np.any(norm<1e-10):raise ValueError('DEGENERATE_OMEGA_AXIS')
    axis=axis/norm[:,None];v=q[:,0]-q[:,1];w=q[:,3]-q[:,2];v-=np.sum(v*axis,axis=1)[:,None]*axis;w-=np.sum(w*axis,axis=1)[:,None]*axis
    return np.degrees(np.arctan2(np.sum(np.cross(v,w)*axis,axis=1),np.sum(v*w,axis=1)))


class PathMeasurements:
    def __init__(self,root,ctx,scale):
        self.root=root;self.m=Measurements(ctx);self.ctx=ctx;self.scale=scale;self.ref=read(Path(root)/f'path_INPUT_restraints/s{ctx["panel_index"]:02d}.json')
        self.angles=np.array([v['ids'] for v in self.ref['angles']],dtype=int);self.angle_mu=np.array([v['target'] for v in self.ref['angles']]);self.angle_sigma=np.array([v['sigma'] for v in self.ref['angles']]);self.bonds=np.array([v['ids'] for v in self.ref['bonds']],dtype=int);self.bond_mu=np.array([v['target'] for v in self.ref['bonds']]);self.bond_sigma=np.array([v['sigma'] for v in self.ref['bonds']])
        ri=self.m.ri.numpy();names=ctx['x']['prot_atom_name'];lookup={(int(r),str(n).strip()):i for i,(r,n) in enumerate(zip(ri,names))};quads=[]
        for left,right in ctx['x']['prot_peptide_res_pair_index'].T.tolist():
            q=[lookup.get((left,'CA')),lookup.get((left,'C')),lookup.get((right,'N')),lookup.get((right,'CA'))]
            if any(i is None for i in q):raise ValueError('FIXED_PEPTIDE_OMEGA_REFERENCE_INCOMPLETE')
            quads.append(q)
        if not quads:raise ValueError('FIXED_OMEGA_EMPTY')
        self.quads=np.array(quads,dtype=int);self.region={}
        for kind,items in [('angle',self.angles),('bond',self.bonds),('omega',self.quads)]:
            self.region[kind]=np.array([self.m.region[int(ri[ids[0]])] if len({self.m.region[int(ri[i])] for i in ids})==1 else ('R5' if any(self.m.region[int(ri[i])]=='R5' for i in ids) else 'boundary') for ids in items])
        self.holo_z=self.geometry(ctx['p'].numpy())[0];self.holo_contacts=self.contacts(ctx['p'].numpy(),ctx['l'].numpy());self.index=ctx['panel_index'];self.Np=self.m.Np

    def geometry(self,p):
        p=np.asarray(p,dtype=float);q=p[self.angles];a=q[:,0]-q[:,1];b=q[:,2]-q[:,1];den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
        if np.any(den<1e-10):raise ValueError('DEGENERATE_CONNECTING_ANGLE')
        degrees=np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1)/den,-1,1)));ez=np.maximum(np.abs(degrees-self.angle_mu)/self.angle_sigma-4,0.);length=np.linalg.norm(p[self.bonds[:,0]]-p[self.bonds[:,1]],axis=1);bz=np.maximum(np.abs(length-self.bond_mu)/self.bond_sigma-4,0.)
        omega=omega_degrees(p[self.quads]);absomega=np.abs(omega);distance=np.minimum(absomega,180-absomega);oz=np.maximum(distance-30,0)/30
        return dict(angle=ez/(1+ez),bond=bz/(1+bz),omega=oz/(1+oz)),dict(angle_degrees=degrees,bond_length_A=length,omega_degrees=omega,angle_excess_sigma=ez,bond_excess_sigma=bz,omega_excess_fraction=oz)

    def contacts(self,p,l):
        xyz=np.concatenate((p,l)).astype(float);ids=self.m.heavyids;radius=self.m.radius;xx=xyz[ids];pairs=cKDTree(xx).query_pairs(float(2*radius.max()),output_type='ndarray');out={}
        if not len(pairs):return out
        ex=np.maximum(radius[pairs[:,0]]+radius[pairs[:,1]]-np.linalg.norm(xx[pairs[:,0]]-xx[pairs[:,1]],axis=1)-.4,0.)
        for pair,e in zip(ids[pairs],ex):
            if e<=0:continue
            i,j=map(int,pair)
            if (i,j) in self.ctx['excluded']:continue
            out[(i,j)]=float(e)
        return out

    def collision_from_events(self,events):
        grouped={k:dict(count=0,values=[]) for k in ['PP','PL','LL']}
        for (i,j),v in events.items():
            if v<=0:continue
            kind='PP' if j<self.Np else 'LL' if i>=self.Np else 'PL';grouped[kind]['count']+=1;grouped[kind]['values'].append(v/(v+.4))
        result={}
        for kind,g in grouped.items():
            nu=self.scale['collision'][kind];result[kind]=risk_summary(g['values'],g['count'],nu['count'],nu['severity'],weights=(.4,.25,.35))
        return result

    def geometry_aggregate(self,events):
        out={};total=0.;cw=dict(angle=.60,bond=.15,omega=.25);rw=dict(R5=.5,boundary=.25,outside=.25)
        for kind,z in events.items():
            for region in ['R5','boundary','outside']:
                v=z[self.region[kind]==region];key=('local' if kind=='bond' else kind)+'/'+region;nu=self.scale['geometry'][key];agg=risk_summary(v[v>0].tolist(),int((v>0).sum()),nu['count'],nu['severity']);out[kind+'/'+region]=agg;total+=cw[kind]*rw[region]*agg['F']
        return total,out

    def measure(self,states,raw_array_path=None):
        if len(states)!=21:raise ValueError('PHYSICAL_PATH_MUST_HAVE_X0_THROUGH_X20')
        initial_p=states[0].prot_atom_pos.numpy();initial_l=states[0].lig_atom_pos.numpy();z0,_=self.geometry(initial_p);c0=self.contacts(initial_p,initial_l);running_z={k:v.copy() for k,v in z0.items()};contact_history=ContactHistory(c0);rows=[];transitions=[];previous_p=initial_p;previous_l=initial_l;previous_z=z0
        ri=self.m.ri.numpy();heavy=self.ctx['heavy'].numpy();residue_atoms={r:np.flatnonzero((ri==r)&heavy) for r in self.m.region};refp=self.ctx['p'].numpy();previous_err={r:float(np.linalg.norm(initial_p[ids]-refp[ids],axis=1).mean()) for r,ids in residue_atoms.items() if len(ids)}
        raw_geometry={k:[] for k in z0};raw_contacts=[]
        for t,state in enumerate(states):
            p=state.prot_atom_pos.numpy();l=state.lig_atom_pos.numpy()
            if not np.isfinite(p).all() or not np.isfinite(l).all():raise ValueError('NONFINITE_SAVED_PHYSICAL_STATE')
            z,raw=self.geometry(p);contacts=self.contacts(p,l);late=t/20>=.7
            for k,v in z.items():raw_geometry[k].append(v)
            raw_contacts.extend((t,i,j,v) for (i,j),v in contacts.items())
            damage={k:np.maximum.reduce([np.maximum(v-np.maximum(z0[k],self.holo_z[k]),0),np.maximum(v-np.maximum(running_z[k],self.holo_z[k]),0),np.maximum(v-self.holo_z[k],0) if late else np.zeros_like(v)]) for k,v in z.items()}
            contact_damage={};new_count=redamage_count=late_count=history_min_count=first_count=persistent_count=0;history=contact_history.describe(contacts,self.holo_contacts)
            for pair,v in contacts.items():
                h=self.holo_contacts.get(pair,0);start=c0.get(pair,0);new=max(0.,v-max(start,h)-.002);above_min=history[pair]['above_historical_min'];redamage=history[pair]['redamage'];residual=max(0.,v-h-.002) if late else 0.;extra=max(new,above_min,residual)
                if extra>0:contact_damage[pair]=extra
                new_count+=new>0;redamage_count+=redamage>0;late_count+=residual>0;history_min_count+=above_min>0;first_count+=history[pair]['first_appearance'];persistent_count+=history[pair]['persistent']
            G,gd=self.geometry_aggregate(damage);C=self.collision_from_events(contact_damage)
            row=dict(t=t/20,step=t,G_path_proxy=G,C_path_proxy={k:v['F'] for k,v in C.items()},geometry_groups=gd,collision_groups=C,
                absolute_contact_count=len(contacts),absolute_contact_max_A=max(contacts.values(),default=0.),contacts_new_vs_initial_holo=new_count,contacts_redamaged=redamage_count,contacts_late_residual=late_count,
                contacts_above_historical_min=history_min_count,contacts_first_seen=first_count,contacts_persistent_from_previous=persistent_count,
                contact_categories_overlap=True,redamage_definition='Previously witnessed excess decrease by >.002 A, then increase above historical minimum and holo floor; first appearance alone is not redamage.',
                absolute_geometry={k:dict(positive=int((v>0).sum()),max=float(v.max()),sum=float(v.sum())) for k,v in z.items()},late=late,
                scope='Light connecting angles/C-N/frozen apo-CDL plus omega-planarity proxy; no Rama/rotamer zero fill or per-step holoPLIF. Native terminal measures independent.')
            rows.append(row)
            if t:
                movement={};holo_worsening={};local_damage={}
                dp=np.linalg.norm(p-previous_p,axis=1);dl=np.linalg.norm(l-previous_l,axis=1)
                for region in ['R5','boundary','outside']:
                    rr=[r for r in self.m.regions[region] if len(residue_atoms[r])];values=[float(np.sqrt(np.square(dp[residue_atoms[r]]).mean())) for r in rr]
                    movement[region]=dict(residue_macro_RMS_A=float(np.mean(values)) if values else None,p95_residue_A=float(np.quantile(values,.95)) if values else None,max_atom_A=float(dp[np.concatenate([residue_atoms[r] for r in rr])].max()) if rr else None)
                    changes=[]
                    for r in rr:
                        e=float(np.linalg.norm(p[residue_atoms[r]]-refp[residue_atoms[r]],axis=1).mean());changes.append(max(0.,e-previous_err[r]));previous_err[r]=e
                    holo_worsening[region]=max(changes,default=0.)
                    local_damage[region]=max((float(np.maximum(z[k]-previous_z[k],0)[self.region[k]==region].max()) for k in z if bool((self.region[k]==region).any())),default=0.)
                transitions.append(dict(before=t-1,after=t,ligand_RMS_A=float(np.sqrt(np.square(dl).mean())),ligand_max_A=float(dl.max()),regions=movement,holo_worsening_A=holo_worsening,local_new_geometry_fraction=local_damage,last_transition=t==20,
                    jump_gating='Actual physical movement later calibrated on q0development; only with local damage/holo deterioration, not displacement alone.'))
            running_z={k:np.minimum(running_z[k],v) for k,v in z.items()};contact_history.update(contacts);previous_p=p;previous_l=l;previous_z=z
        assert len(rows)==21 and len(transitions)==20 and transitions[-1]['after']==20
        movement_diagnostic={}
        for region in ['R5','boundary','outside']:
            rr=[r for r in self.m.regions[region] if len(residue_atoms[r])];direct=float(np.mean([np.sqrt(np.square(np.linalg.norm(states[-1].prot_atom_pos.numpy()[residue_atoms[r]]-initial_p[residue_atoms[r]],axis=1)).mean()) for r in rr]))
            length=sum(v['regions'][region]['residue_macro_RMS_A'] for v in transitions);movement_diagnostic[region]=dict(physical_path_length_A=length,direct_displacement_A=direct,excess_length_A=max(0.,length-direct))
        ligand_direct=float(np.sqrt(np.square(np.linalg.norm(states[-1].lig_atom_pos.numpy()-initial_l,axis=1)).mean()));ligand_length=sum(v['ligand_RMS_A'] for v in transitions)
        movement_diagnostic['ligand']=dict(physical_path_length_A=ligand_length,direct_displacement_A=ligand_direct,excess_length_A=max(0.,ligand_length-ligand_direct))
        if raw_array_path is not None:
            target=Path(raw_array_path)
            if target.exists():raise ValueError('PRESERVE_RAW_MEASUREMENT_ARRAYS')
            np.savez_compressed(target,**{'geometry_'+k:np.stack(v) for k,v in raw_geometry.items()},contacts_t_i_j_excess_A=np.asarray(raw_contacts,dtype=float).reshape(-1,4),omega_atom_quads=self.quads,angle_atom_triples=self.angles,bond_atom_pairs=self.bonds)
        return dict(states=rows,transitions=transitions,state_count=21,transition_count=20,physical_positions_reused=True,final_state_separate=True,midpoint_indices=list(range(1,20)),terminal_index=20,
            Pm_diagnostic_only=movement_diagnostic,motion_not_in_reward=True,no_OT_or_kinetic_energy_claim=True,
            raw_geometry_and_all_contact_identity_arrays=str(raw_array_path) if raw_array_path is not None else None,
            existing_and_redamage_late_separated=True,raw_or_preO_reconstruction_for_quality=0,no_path_truth_or_real_time_claim=True)
