"""One CPU measurement route for both research rewards; no policy input.

Existing core/symmetry/chi and legal protein atom swaps are reused. Native
MolProbity results remain independent of named heavy-overlap and frozen INPUT
path proxies. Scopes and failures are explicit; no missing-term zeros.
"""
from pathlib import Path
import collections
import json
import math
import numpy as np
import torch
from scipy.spatial import cKDTree
from joint_trajectory_reward import risk_summary,bottleneck


def read(p):return json.loads(Path(p).read_text())
def native_identity(row):
    if 'atoms_info' in row:
        identity=tuple(sorted(tuple(str(atom.get(k,'')).strip() for k in ['chain_id','resseq','icode','altloc','name']) for atom in row['atoms_info']))
    elif 'atoms_name' in row:
        n=len(row['atoms_name']);atoms=[tuple(str(row.get('atoms_'+field,['']*n)[i]).strip() for field in ['chain_id','resseq','icode','altloc','name']) for i in range(n)];identity=min(tuple(atoms),tuple(reversed(atoms)))
    elif 'target_chain_id' in row:
        identity=tuple(sorted([tuple(str(row.get(k,'')).strip() for k in ['chain_id','resseq','icode','altloc','name']),tuple(str(row.get('target_'+k,'')).strip() for k in ['chain_id','resseq','icode','altloc','name'])]))
    elif any(k in row for k in ['src_atom_id','source_atom_id','target_atom_id']):identity=tuple(sorted(str(v).strip() for k,v in row.items() if k.endswith('atom_id')))
    elif 'chain_id' in row:identity=tuple(str(row.get(k,'')).strip() for k in ['chain_id','resseq','icode','altloc','resname','prev_resseq','prev_icode'])
    else:raise ValueError('UNKNOWN_NATIVE_IDENTITY_SCHEMA')
    return json.dumps(identity,separators=(',',':'))


def native_events(folder):
    folder=Path(folder);full=folder/('cctbx_full_chiral_parse_fixed.json' if (folder/'cctbx_full_chiral_parse_fixed.json').exists() else 'cctbx_full.json');obj=read(full);events={};statuses={}
    def visit(name,node):
        if not isinstance(node,dict):return
        if node.get('status')=='NA':statuses[name]='NA';return
        if 'flat_results' in node:
            statuses[name]='MEASURED';events[name]={}
            for row in node['flat_results']:
                if row.get('outlier') is False:continue
                identity=native_identity(row);score=row.get('score');continuous=name in ['bond_angle/mp_angles','bond_angle/mp_bonds'] and score is not None
                excess=max(abs(float(score))-4,0.) if continuous else 1.;severity=excess/(1+excess) if continuous else 1.
                events[name][identity]=dict(severity=severity,raw_score=score,excess_sigma=excess if continuous else None,native=row)
        for key,value in node.items():
            if isinstance(value,dict) and key not in ['summary_results','hierarchical_results']:visit(name+'/'+key,value)
    for name,node in obj.items():visit(name,node)
    required=['ramalyze','rotalyze','omegalyze','cbetadev','bond_angle/mp_angles','bond_angle/mp_bonds','chiral_validation']
    if any(statuses.get(k)!='MEASURED' for k in required):raise ValueError('NATIVE_GEOMETRY_UNDEFINED:'+str(statuses))
    return events


class Measurements:
    def __init__(self,ctx):
        self.ctx=ctx;self.x=ctx['x'];self.mapping=ctx['mapping'];self.ri=self.x['prot_atom_res_index'].long();self.refp=ctx['p'];self.refl=ctx['l'];self.Np=len(self.refp)
        keys=lambda values:{(str(k[0]).strip(),int(k[1]),str(k[2]).strip()) for k in values}
        r5=keys(self.mapping['R5_residue_keys']);boundary=keys(self.mapping['boundary_residue_keys'])-r5;self.reskeys=[(str(k[0]).strip(),int(k[1]),str(k[2]).strip()) for k in self.mapping['protein_residue_keys']]
        self.region={i:'R5' if k in r5 else 'boundary' if k in boundary else 'outside' for i,k in enumerate(self.reskeys)};self.key_region={k:self.region[i] for i,k in enumerate(self.reskeys)}
        self.regions={k:sorted(i for i,v in self.region.items() if v==k) for k in ['R5','boundary','outside']}
        self.bb_by_res={};self.sidechain={}
        names=self.x['prot_atom_name'];heavy=ctx['heavy'].bool();valid=ctx['valid'].bool()
        for r in range(len(self.reskeys)):
            ids=(self.ri==r).nonzero().flatten().tolist();bb={str(names[i]).strip():i for i in ids if str(names[i]).strip() in ['N','CA','C','O'] and bool(valid[i])}
            if len(bb)==4:self.bb_by_res[r]=[bb[k] for k in ['N','CA','C','O']]
            sc=[i for i in ids if names[i].strip() not in ['N','CA','C','O','OXT'] and bool(heavy[i]&valid[i])]
            if sc and self.region[r]=='R5':self.sidechain[r]=sc
        self.BO_res={k:[r for r in self.regions[k] if r in self.bb_by_res] for k in ['boundary','outside']}
        if any(not v for v in self.BO_res.values()) or not self.sidechain:raise ValueError('FIXED_BO_OR_SC_REFERENCE_UNDEFINED')
        from multiflowdock.data_v2.pose_quality import _protein_swaps
        self.swaps=_protein_swaps(self.x,ctx['valid']);self.ref_native=native_events(Path(ctx['reference_path'])/'holo')
        self.refxyz=np.concatenate((self.refp.numpy(),self.refl.numpy())).astype(float);self.heavyids=np.flatnonzero(ctx['joint_heavy']);self.radius=ctx['radii'][self.heavyids]

    def recovery(self,p,l):
        from multiflowdock.dynamic_v2.evaluation import _proper_kabsch
        from multiflowdock.models.terminal_complex_quality import chi_geometry
        p=torch.as_tensor(p).float();l=torch.as_tensor(l).float();ctx=self.ctx;core=ctx['core'];rot,_=_proper_kabsch(p[core],ctx['p'][core]);pf=(p-p[core].mean(0))@rot.T+ctx['p'][core].mean(0);lf=(l-p[core].mean(0))@rot.T+ctx['p'][core].mean(0)
        pose=float((lf[None]-ctx['l'][ctx['permutations']]).square().sum(-1).mean(-1).min().sqrt());BB=float((pf[ctx['bb']]-ctx['p'][ctx['bb']]).square().sum(-1).mean().sqrt())
        theta,present=chi_geometry(p,ctx['quads'],torch.isfinite(p).all(-1),ctx['inp']);req=ctx['req'];period=ctx['period'];cr=ctx['cr']
        if not bool(present[req].all()):raise ValueError('CANDIDATE_CHI_MEASUREMENT_UNDEFINED')
        err=((theta-ctx['target_angle']+period/2)%period-period/2).abs();byres=[r for r in self.regions['R5'] if bool((req&(cr==r)).any())]
        chi=sum(float(err[req&(cr==r)].mean()*180/math.pi) for r in byres)/len(byres);X=sum(float((1-err[req&(cr==r)]/(period[req&(cr==r)]/2)).mean()) for r in byres)/len(byres)
        by_res_BB={r:float((pf[ids]-ctx['p'][ids]).square().sum(-1).mean().sqrt()) for r,ids in self.bb_by_res.items()}
        BO_raw={k:sum(by_res_BB[r] for r in rr)/len(rr) for k,rr in self.BO_res.items()};BO_quality={k:1/(1+v*v) for k,v in BO_raw.items()};BO=bottleneck([BO_quality['boundary'],BO_quality['outside']],.2,[.5,.5])
        scores=[]
        for r,ids in self.sidechain.items():
            d=(pf[ids]-ctx['p'][ids]).norm(dim=-1);score=float((1/(1+d)).mean())
            for group in self.swaps:
                if not any(a in ids or b in ids for a,b in group):continue
                perm={i:i for i in ids}
                for a,b in group:
                    if a in perm and b in perm:perm[a]=b;perm[b]=a
                alt=(pf[ids]-ctx['p'][[perm[i] for i in ids]]).norm(dim=-1);score=max(score,float((1/(1+alt)).mean()))
            scores.append(score)
        return dict(L=1/(1+pose/2),B5=1/(1+BB*BB),BO=BO,X=max(0.,min(1.,X)),SC=sum(scores)/len(scores),S2=pose<2,
            pose_rmsd_A=pose,BB_R5_A=BB,chi_R5_resmacro_deg=chi,BO_macro_BB_A=BO_raw,BO_quality=BO_quality,BO_residue_counts={k:len(v) for k,v in self.BO_res.items()},SC_residues=len(scores),sidechain_correspondence='Existing legal whole-residue SWAPS; original chi period unchanged includingARG.',
            outside_tail=dict(p95_A=float(np.quantile([by_res_BB[r] for r in self.BO_res['outside']],.95)),max_A=max(by_res_BB[r] for r in self.BO_res['outside'])))

    def plif(self,folder):
        native=read(Path(self.ctx['reference_path'])/'holo/PLIF_reduce_counts.json');pred=read(Path(folder)/'PLIF_reduce_counts.json');status=read(Path(folder)/'PLIF.json')
        if status.get('status')!='MEASURED':raise ValueError('PLIF_TECHNICAL_FAILURE')
        vector=lambda z:{(r['interaction'],r['chain'],int(r['residue'])):int(r['count']) for r in z['rows']};a,b=vector(native),vector(pred);N=sum(a.values());P=sum(b.values());TP=sum(min(v,b.get(k,0)) for k,v in a.items())
        if N<=0:raise ValueError('FIXED_REFERENCE_PLIF_EMPTY')
        F1=2*TP/(N+P);recall=TP/N;precision=TP/P if P else 0.;types=sorted({k[0] for k in a});macro=[]
        for kind in types:
            n=sum(v for k,v in a.items() if k[0]==kind);p=sum(v for k,v in b.items() if k[0]==kind);tp=sum(min(v,b.get(k,0)) for k,v in a.items() if k[0]==kind);macro.append(2*tp/(n+p))
        if abs(F1-status['f1'])>1e-12:raise ValueError('PLIF_COUNT_SCHEMA_MISMATCH')
        fm=sum(macro)/len(macro)
        from rl_metric_records_v2 import PLIF_VERSION
        return dict(metric_version=PLIF_VERSION,aggregation='interaction type x chain x residue count; no atom identity in TP',IA=.5*F1+.3*recall+.2*precision,IB=.35*F1+.2*recall+.25*fm+.2*precision,F1=F1,recall=recall,precision=precision,F1macro=fm,N=N,P=P,TP=TP,
            precision_zero_prediction_convention='reward precision0 ifP0, native metric NA retained separately; not tool failure zero fill',native_status=status['status'])

    def event_region(self,identity):
        value=json.loads(identity);raw=[tuple(k[:3]) for k in value] if value and isinstance(value[0],list) else [tuple(value[:3])];regs=[]
        for chain,num,icode in raw:
            key=(str(chain).strip(),int(num),str(icode).strip());regs.append(self.key_region[key])
        return 'R5' if 'R5' in regs else 'boundary' if 'boundary' in regs else 'outside'

    def geometry_events(self,folder):
        measured=native_events(folder);groups=collections.defaultdict(lambda:dict(count=0,values=[],new_ids=[],persistent_ids=[],worsened_ids=[]))
        categories={'bond_angle/mp_angles':'angle','omegalyze':'omega','ramalyze':'rama','rotalyze':'rotamer','bond_angle/mp_bonds':'local','cbetadev':'local','chiral_validation':'local'}
        for kind,cat in categories.items():
            for identity,event in measured[kind].items():
                value=json.loads(identity)
                if kind in ['bond_angle/mp_angles','bond_angle/mp_bonds'] and len({tuple(a[:3]) for a in value})==1:continue # scope: connecting geometry, not frozen internal angles
                region=self.event_region(identity);out=groups[cat+'/'+region];reference=self.ref_native[kind].get(identity);refseverity=reference['severity'] if reference else 0.;v=max(0.,event['severity']-refseverity)
                if reference is None:out['count']+=1;out['new_ids'].append(identity)
                else:out['persistent_ids'].append(identity)
                if v>0:out['values'].append(v);out['worsened_ids'].append(identity)
        return {cat+'/'+region:groups[cat+'/'+region] for cat in ['angle','omega','rama','rotamer','local'] for region in ['R5','boundary','outside']}

    def collision_events(self,p,l,epsilon_A=.002):
        xyz=np.concatenate((np.asarray(p),np.asarray(l))).astype(float);ids=self.heavyids;xx=xyz[ids];pairs=cKDTree(xx).query_pairs(float(2*self.radius.max()),output_type='ndarray');ctx=self.ctx
        result={k:dict(count=0,values=[],absolute_count=0,absolute_sum_excess_A=0.,absolute_max_A=0.,worst_pairs=[]) for k in ['PP','PL','LL']}
        if not len(pairs):return result
        keep=np.array([(min(int(ids[a]),int(ids[b])),max(int(ids[a]),int(ids[b]))) not in ctx['excluded'] for a,b in pairs]);pairs=pairs[keep];glob=ids[pairs]
        distance=np.linalg.norm(xx[pairs[:,0]]-xx[pairs[:,1]],axis=-1);excess=np.maximum(self.radius[pairs[:,0]]+self.radius[pairs[:,1]]-distance-.4,0.);refdistance=np.linalg.norm(self.refxyz[glob[:,0]]-self.refxyz[glob[:,1]],axis=-1);refexcess=np.maximum(self.radius[pairs[:,0]]+self.radius[pairs[:,1]]-refdistance-.4,0.)
        for pair,d,h in zip(glob,excess,refexcess):
            if d<=0:continue
            i,j=map(int,pair);kind='PP' if j<self.Np else 'LL' if i>=self.Np else 'PL';out=result[kind];out['absolute_count']+=1;out['absolute_sum_excess_A']+=float(d);out['absolute_max_A']=max(out['absolute_max_A'],float(d));u=max(0.,float(d-h)-epsilon_A)
            if u>0:
                out['count']+=1;out['values'].append(u/(u+.4));out['worst_pairs'].append(dict(i=i,j=j,excess_A=float(d),reference_excess_A=float(h),new_excess_A=u))
        for out in result.values():out['worst_pairs']=sorted(out['worst_pairs'],key=lambda x:-x['new_excess_A'])[:5]
        return result

    def aggregate(self,geometry,collision,calibration):
        region_weight=dict(R5=.5,boundary=.25,outside=.25);category_weight=dict(angle=.4,omega=.25,rama=.15,rotamer=.12,local=.08);detail={};G=0.
        for key,event in geometry.items():
            nu=calibration['geometry'][key];v=risk_summary(event['values'],event['count'],nu['count'],nu['severity']);detail[key]=v;cat,region=key.split('/');G+=region_weight[region]*category_weight[cat]*v['F']
        out=dict(G=G,geometry_groups=detail)
        for kind,axes in [('PP','CPP'),('PL','CPL'),('LL','CLL')]:
            e=collision[kind];nu=calibration['collision'][kind];v=risk_summary(e['values'],e['count'],nu['count'],nu['severity'],weights=(.4,.25,.35));out[axes]=v['F'];out['collision_'+kind]=v
        return out

    def invalid(self,p,l):
        p=np.asarray(p,dtype=float);l=np.asarray(l,dtype=float);ctx=self.ctx
        if not np.isfinite(p).all() or not np.isfinite(l).all():return ['NONFINITE_GENERATED_COORDINATES']
        xyz=np.concatenate((p,l));edge=ctx['bonds'];error=np.abs(np.linalg.norm(xyz[edge[0]]-xyz[edge[1]],axis=-1)-ctx['bondlength']);bad=[]
        if len(error) and error.max()>.05:bad.append('ENCODED_COVALENT_INVARIANT_BREAK')
        seed=self.x['lig_atom_pos_seed'].numpy()
        for q in ctx['chirals']:
            if np.linalg.det(l[q[1:]]-l[q[0]])*np.linalg.det(seed[q[1:]]-seed[q[0]])<0:bad.append('LIGAND_CHIRAL_INVERSION');break
        return bad
