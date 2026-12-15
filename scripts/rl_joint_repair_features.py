"""Raw reference-identity features from existing native/physical evidence.

No learned scorer, coordinates generated, native tools invoked or stage-selected
scales. Coordinates/target references are evaluation/reward-only. Identity and
measurement failures raise; a technical NA is not a fabricated chemical zero.
"""
from pathlib import Path
import json
import math

CATEGORIES=('ramalyze','rotalyze','cbetadev','omegalyze','bond_angle/mp_bonds',
            'bond_angle/mp_angles','clashscore2','chiral_validation')
REGIONS=('whole','R5','boundary','outside')


def read(path):return json.loads(Path(path).read_text())


def native_identity(row):
    # Same mature project atom-identity convention, copied arithmetically so
    # extracting a saved native result never imports Torch or a model.
    if 'atoms_info' in row:
        value=tuple(sorted(tuple(str(a.get(k,'')).strip() for k in
              ['chain_id','resseq','icode','altloc','name']) for a in row['atoms_info']))
    elif 'atoms_name' in row:
        n=len(row['atoms_name']);atoms=[tuple(str(row.get('atoms_'+k,['']*n)[i]).strip()
              for k in ['chain_id','resseq','icode','altloc','name']) for i in range(n)]
        value=min(tuple(atoms),tuple(reversed(atoms)))
    elif 'target_chain_id' in row:
        value=tuple(sorted(tuple(str(row.get(prefix+k,'')).strip() for k in
              ['chain_id','resseq','icode','altloc','name']) for prefix in ['','target_']))
    elif 'chain_id' in row:
        value=tuple(str(row.get(k,'')).strip() for k in
              ['chain_id','resseq','icode','altloc','resname','prev_resseq','prev_icode'])
    else:raise ValueError('UNSUPPORTED_NATIVE_IDENTITY_NOT_ZERO')
    return json.dumps(value,separators=(',',':'))


def native_raw(folder):
    folder=Path(folder);p=folder/'cctbx_full_chiral_parse_fixed.json'
    if not p.exists():p=folder/'cctbx_full.json'
    obj=read(p);out={}
    def visit(name,node):
        if not isinstance(node,dict):return
        if name in CATEGORIES:
            if node.get('status')=='NA' or 'flat_results' not in node:
                raise ValueError('NATIVE_REQUIRED_CATEGORY_UNDEFINED:'+name)
            events={}
            for row in node['flat_results']:
                if row.get('outlier') is False:continue
                if name in ['bond_angle/mp_angles','bond_angle/mp_bonds']:
                    if row.get('score') is None:raise ValueError('NATIVE_Z_UNDEFINED')
                    severity=max(0.,abs(float(row['score']))-4.)
                elif name=='clashscore2':
                    if row.get('overlap') is None:raise ValueError('PROBE_OVERLAP_UNDEFINED')
                    severity=max(0.,abs(float(row['overlap']))-.4)
                else:severity=1.
                if not math.isfinite(severity):raise ValueError('NATIVE_NONFINITE_SEVERITY')
                identity=native_identity(row)
                if identity in events:raise ValueError('NATIVE_DUPLICATE_IDENTITY')
                events[identity]=severity
            out[name]=events
        for key,value in node.items():
            if isinstance(value,dict) and key not in ['summary_results','hierarchical_results']:
                visit(name+'/'+key,value)
    for name,node in obj.items():visit(name,node)
    if set(out)!=set(CATEGORIES):raise ValueError('ALL_EIGHT_NATIVE_RAW_REQUIRED')
    return out


def region_of(identity,mapping):
    value=json.loads(identity)
    atoms=[v[:3] for v in value] if value and isinstance(value[0],list) else [value[:3]]
    keys=[(str(a).strip(),int(b),str(c).strip()) for a,b,c in atoms]
    r5={tuple(v) for v in mapping['R5_residue_keys']}
    boundary={tuple(v) for v in mapping['boundary_residue_keys']}-r5
    if any(k in r5 for k in keys):return 'R5'
    if any(k in boundary for k in keys):return 'boundary'
    valid={tuple(v) for v in mapping['protein_residue_keys']}
    if not all(k in valid for k in keys):raise ValueError('NATIVE_UNKNOWN_RESIDUE_IDENTITY')
    return 'outside'


def _triple(features,prefix,count,severity):
    values=sorted((float(v) for v in severity if v>0),reverse=True)
    if count<0 or any(not math.isfinite(v) for v in values):raise ValueError('RAW_FEATURE_NONFINITE')
    features[prefix+'/count']=float(count)
    features[prefix+'/severity']=math.fsum(values)
    features[prefix+'/tail']=math.fsum(values[:3])/3


def native_features(predicted,apo,holo,mapping):
    out={}
    for category in CATEGORIES:
        p=predicted[category]
        for reference_name,reference in [('apo',apo[category]),('holo',holo[category])]:
            # New event plus persistent severity INCREMENT; inherited absolute
            # score is contextual, not mistaken for generated new damage.
            all_ids=set(p)-set(reference)
            for region in REGIONS:
                include=lambda k:region=='whole' or region_of(k,mapping)==region
                new=[k for k in all_ids if include(k)]
                excess=[max(0.,v-reference.get(k,0.)) for k,v in p.items() if include(k)]
                _triple(out,f'native/{category}/{reference_name}/{region}',len(new),excess)
    return out


def path_features(measurement):
    """Keep original identity-history path evidence, remove outer count caps.

    Existing sum of per-event bounded severities is retained with its explicit
    semantics: it is not renamed an unbounded z or penetration sum. Terminal
    native continuous severities above come directly from raw native output.
    """
    curve=measurement['path_measurements'];states=curve['states']
    if [v['step'] for v in states]!=list(range(21)):
        raise ValueError('COMPLETE_PHYSICAL21_NODES_REQUIRED')
    out={};weights=[(t/20)**2 for t in range(1,20)]
    groups=[]
    for region in ['R5','boundary','outside']:
        for kind in ['angle','bond','omega']:groups.append(('geometry',kind+'/'+region))
    groups += [('collision',kind) for kind in ['PP','PL','LL']]
    for family,key in groups:
        rows=[node[family+'_groups'][key] for node in states[1:20]]
        for field,name in [('count','count'),('sum_severity','severity')]:
            values=[float(v[field]) for v in rows]
            out[f'path/{family}/{key}/mean/{name}']=math.fsum(w*v for w,v in zip(weights,values))/math.fsum(weights)
            out[f'path/{family}/{key}/peak/{name}']=max(values)
        # Tail retains fixed K=3; the saved original entries carry exact
        # bounded per-event severity, not an event-rate-dependent denominator.
        tail=[math.fsum(v['topK'][:3])/3 for v in rows]
        out[f'path/{family}/{key}/mean/tail']=math.fsum(w*v for w,v in zip(weights,tail))/math.fsum(weights)
        out[f'path/{family}/{key}/peak/tail']=max(tail)
    return out


def physical_floors(features):
    # One event, one native sigma, one Angstrom penetration, or one fixed-K
    # event fraction; these floors are declared before stage review.
    out={}
    for key in features:
        if key.endswith('/count'):out[key]=1.
        elif key.endswith('/tail'):out[key]=1./3
        elif key.startswith('native/clashscore2/'):out[key]=.4
        else:out[key]=1.
    return out
