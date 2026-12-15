"""Measurement metadata/report adapters; no native tool or model execution."""
import json
import math

from rl_joint_repair_features import CATEGORIES, region_of

PLIF_VERSION = 'PLIF_residue_type_count_v1'
REPORT_VERSION = 'official_terminal_evidence_v2'


def count_plif(reference, predicted):
    """Same type x chain x residue count definition. Not atom-pair recovery."""
    vector = lambda rows: {(r['interaction'],r['chain'],int(r['residue'])):int(r['count']) for r in rows}
    a,b=vector(reference),vector(predicted);N=sum(a.values());P=sum(b.values())
    if N<=0:raise ValueError('FIXED_REFERENCE_PLIF_EMPTY')
    if any(v<0 for v in [*a.values(),*b.values()]):raise ValueError('NEGATIVE_PLIF_COUNT')
    TP=sum(min(v,b.get(k,0)) for k,v in a.items());f1=2*TP/(N+P);recall=TP/N;precision=TP/P if P else 0.
    types=sorted({k[0] for k in a});macro=[]
    for kind in types:
        n=sum(v for k,v in a.items() if k[0]==kind);p=sum(v for k,v in b.items() if k[0]==kind)
        tp=sum(min(v,b.get(k,0)) for k,v in a.items() if k[0]==kind);macro.append(2*tp/(n+p))
    fm=sum(macro)/len(macro)
    return dict(IA=.5*f1+.3*recall+.2*precision,IB=.35*f1+.2*recall+.25*fm+.2*precision,
                F1=f1,recall=recall,precision=precision,F1macro=fm,N=N,P=P,TP=TP)


def plif_participants(ifp, mapping=None):
    """Keep raw ProLIF parent atom indices even if stable mapping is unavailable.

    Optional mapping is explicitly supplied for this prepared molecular system,
    not borrowed by atom index from another preparation. No atom-level reward.
    """
    rows=[]
    for (lr,pr),interactions in ifp.items():
        for kind,entries in interactions.items():
            for event in entries:
                raw=event.get('parent_indices');stable=None;status='NA_NO_VERIFIED_PARENT_MAPPING'
                if mapping is not None and mapping.get('status')=='VERIFIED_FOR_THIS_PREPARATION' and raw:
                    try:
                        stable={part:[mapping[part][str(i)] for i in raw[part]] for part in ['ligand','protein']}
                        status='MAPPED'
                    except KeyError:status='NA_INCOMPLETE_PARENT_MAPPING'
                # np scalars/arrays are serialized by the caller, not relabeled.
                rows.append(dict(interaction=kind,protein_residue=dict(chain=pr.chain,number=int(pr.number),name=pr.name),
                    ligand_residue=str(lr),raw_metadata=event,prepared_parent_indices=raw,
                    stable_atom_ids=stable,mapping_status=status))
    return dict(version=PLIF_VERSION,aggregation='interaction_type x chain x residue count; TP=min',
        events=rows,atom_metadata_only_not_used_in_TP=True,
        insertion_code_scope='Prepared ProLIF residue labels; canonical IDs only when explicit mapping verified')


def pb_report(payload, config):
    """Keep each locked non-RMSD binary subcheck and NA, never certify PP."""
    checks=payload.get('checks',{})
    membership={}
    for module in config.get('modules',[]):
        if module.get('function')=='rmsd' or module.get('name')=='rmsd':continue
        for name in module.get('chosen_binary_test_output',[]):
            key=module.get('rename_outputs',{}).get(name,name).lower().replace(' ','_')
            if 'rmsd' not in key:membership[key]=module.get('name',module.get('function'))
    values={k:checks.get(k) for k in membership}
    if any(v is not None and type(v) is not bool for v in values.values()):
        raise ValueError('PB_BINARY_OR_NA_ONLY')
    covered=payload.get('status')=='MEASURED' and bool(values) and all(v is not None for v in values.values())
    return dict(version=REPORT_VERSION,source='PoseBusters',tool_version=payload.get('version'),
        status='MEASURED' if covered else 'NA',PB_nonRMSD_all_pass=all(values.values()) if covered else None,
        checks=values,module_per_check=membership,failed=[k for k,v in values.items() if v is False],
        NA=[k for k,v in values.items() if v is None],expected_checks=len(values),
        measured_checks=sum(v is not None for v in values.values()),
        legacy_alias='all_measured_physical_checks_pass',
        scope='Locked redock nonRMSD chemical identity, ligand geometry and PL checks; not PP/native certification')


def native_report(predicted, apo, holo, mapping):
    """Identity-level native observations, absolute/new/persistent/repaired.

    Inputs are raw parsed official events: category -> {stable event ID: excess}.
    Whole is derived for review; every event has exactly one partition region.
    """
    records=[]
    known={(str(a).strip(),int(b),str(c).strip()) for a,b,c in mapping['protein_residue_keys']}
    for category in CATEGORIES:
        binary=category not in ('clashscore2','bond_angle/mp_angles','bond_angle/mp_bonds')
        unit='event' if binary else 'A_overlap_above_0.4' if category=='clashscore2' else 'sigma_excess_above_4'
        for refname,ref in [('apo',apo),('holo',holo)]:
            if any(category not in v or v[category] is None for v in [predicted,ref]):
                records.append(dict(family='native/'+category,reference=refname,status='NA',unit=unit,events=None));continue
            p,r=predicted[category],ref[category];events=[]
            for key in sorted(set(p)|set(r)):
                pv,rv=float(p.get(key,0.)),float(r.get(key,0.))
                if not all(math.isfinite(v) and v>=0 for v in [pv,rv]):raise ValueError('NATIVE_SEVERITY_INVALID')
                raw=json.loads(key);atoms=raw if raw and isinstance(raw[0],list) else []
                keys=[tuple(v[:3]) for v in atoms] if atoms else [tuple(raw[:3])]
                if any((str(a).strip(),int(b),str(c).strip()) not in known for a,b,c in keys):
                    raise ValueError('NATIVE_UNKNOWN_RESIDUE_IDENTITY')
                region=region_of(key,mapping)
                cross=len({tuple(a[:3]) for a in atoms})>1 if atoms else None
                events.append(dict(event_id=key,region=region,predicted=key in p,reference_present=key in r,
                    absolute=pv,new=key in p and key not in r,persistent=key in p and key in r,
                    repaired=key in r and key not in p,severity_increment=max(0.,pv-rv),reference_value=rv,
                    atom_or_residue_ID=raw,cross_residue=cross,
                    connecting_backbone=cross and all(a[4] in ('N','CA','C','O','OXT') for a in atoms) if atoms else None))
            records.append(dict(family='native/'+category,reference=refname,status='MEASURED',unit=unit,
                binary=binary,events=events,whole_and_partitions_not_independent=True))
    return dict(version=REPORT_VERSION,records=records,
                scope='Official protein-only native evidence; no invented protein_valid/joint_valid threshold')
