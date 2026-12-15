"""Evaluator-only heavy sphere overlap. Never Probe, energy or model features.

Explicit chemistry/identity declarations are required, not inferred from short
distances. 1-2/1-3 are excluded, 1-4 is reported separately, not scored as an
ordinary nonbonded pair. Hydrogens are identified by element and excluded.
"""
from collections import defaultdict
import itertools
import json
import math

from joint_methods_elements import atomic_number

CONTEXT_VERSION = 'explicit_evaluator_topology_v2'
PROXY_VERSION = 'heavy_nonbond_overlap_v2'
TARGETS = ('PP', 'PL', 'LL')


def element_number(value):
    try:return atomic_number(value)
    except ValueError:return None


def nonnegative(value):
    if value is None:raise ValueError('EXPLICIT_PROXY_PARAMETER_REQUIRED_NOT_ZERO')
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('FINITE_NONNEGATIVE_REQUIRED')
    return value


def target(a, b):
    return 'PP' if a['part'] == b['part'] == 'P' else 'LL' if a['part'] == b['part'] == 'L' else 'PL'


def context(atoms, covalent_bonds, coordination_pairs, chemistry, *, radius_source):
    """Only declared bonds/links: peptide, disulfide and PL links included.

    INPUT/PT tensors are not edited. A legacy `excluded` table is never read.
    Caller owns complete identity/topology provenance; unsupported chemistry
    remains NA even if other targets are measurable.
    """
    result = dict(context_version=CONTEXT_VERSION, atoms=atoms, covalent_bonds=covalent_bonds,
                  coordination_pairs=coordination_pairs, chemistry=chemistry, radius_source=radius_source)
    validate_context(result)
    return result


def validate_context(ctx):
    if ctx.get('context_version') != CONTEXT_VERSION or 'excluded' in ctx:
        raise ValueError('NEW_CONTEXT_REQUIRED_NO_LEGACY_EXCLUSION_REUSE')
    if not ctx.get('radius_source') or not ctx.get('atoms'):
        raise ValueError('EXPLICIT_EVALUATOR_RADII_AND_ATOMS_REQUIRED')
    ids = set()
    for a in ctx['atoms']:
        if a['part'] not in ('P', 'L') or not isinstance(a['id'],str) or not a['id'] or a['id'] in ids:
            raise ValueError('UNIQUE_STABLE_ATOM_IDS_AND_PART_REQUIRED')
        ids.add(a['id'])
        if a.get('region') not in ('R5','boundary','outside'):
            raise ValueError('EXPLICIT_EXCLUSIVE_REGION_REQUIRED')
        if 'element' not in a:raise ValueError('EXPLICIT_ELEMENT_FIELD_REQUIRED')
        if nonnegative(a['radius_A']) == 0 or type(a['present']) is not bool:
            raise ValueError('POSITIVE_RADIUS_AND_PRESENCE_REQUIRED')
        if not isinstance(a['residue_id'], list) or len(a['residue_id']) != 3:
            raise ValueError('STABLE_CHAIN_RESSEQ_ICODE_REQUIRED')
        if 'altloc' not in a or 'altloc_resolved' not in a or 'occupancy' not in a:
            raise ValueError('EXPLICIT_ALTLOC_OCCUPANCY_REQUIRED')
        occupancy=nonnegative(a['occupancy'])
        generated_scope=ctx.get('occupancy_policy')=='generated_atom_slots_source_occupancy_diagnostic'
        if occupancy>1 or (occupancy==0 and not (generated_scope and a['present'])):
            raise ValueError('OCCUPANCY_OUT_OF_SCOPE')
    n = len(ids)
    for field in ('covalent_bonds', 'coordination_pairs'):
        seen = set()
        for pair in ctx[field]:
            if len(pair) != 2 or any(type(i) is not int or not 0 <= i < n for i in pair) or pair[0] == pair[1]:
                raise ValueError('EXPLICIT_BOND_INDEX_OUT_OF_SCOPE')
            p = tuple(sorted(pair))
            if p in seen:
                raise ValueError('DUPLICATE_EXPLICIT_LINK')
            seen.add(p)
    return ctx


def scope_status(ctx, kind):
    rule = ctx['chemistry'].get(kind, {})
    if rule.get('status') != 'SUPPORTED' or not rule.get('source') or any(
            rule.get(k) is not True for k in ('topology_complete', 'crosslinks_complete', 'coordination_complete')):
        return 'UNSUPPORTED_OR_INCOMPLETE_CHEMISTRY'
    parts = {'P'} if kind == 'PP' else {'L'} if kind == 'LL' else {'P', 'L'}
    aa = [a for a in ctx['atoms'] if a['part'] in parts]
    if any(not any(a['part']==part for a in aa) for part in parts):
        return 'MISSING_MOLECULAR_PART'
    if not aa or any(element_number(a['element']) is None for a in aa):
        return 'UNKNOWN_OR_MISSING_ELEMENT'
    if not all(a['present'] for a in aa):
        return 'MISSING_ATOM_COVERAGE'
    if any(a['altloc'] and not a['altloc_resolved'] for a in aa):
        return 'UNRESOLVED_ALTERNATE_CONFORMER'
    if any(element_number(a['element']) not in (1, 6, 7, 8, 9, 15, 16, 17, 35, 53) for a in aa):
        if rule.get('coordination_policy') != 'explicit_pairs_only':
            return 'ELEMENT_OR_COORDINATION_OUT_OF_SCOPE'
    return None


def topology_distances(ctx):
    neighbors = [set() for _ in ctx['atoms']]
    for i, j in ctx['covalent_bonds']:
        neighbors[i].add(j); neighbors[j].add(i)
    result = {}
    for i in range(len(neighbors)):
        seen = {i}; frontier = {i}
        for depth in range(1, 4):
            frontier = set().union(*(neighbors[j] for j in frontier)) - seen if frontier else set()
            for j in frontier:
                result[tuple(sorted((i, j)))] = depth
            seen.update(frontier)
    return result


def summary(events):
    values = [v['excess_A'] for v in events]
    return dict(count=len(values), sum_excess_A=math.fsum(values), max_excess_A=max(values, default=0.), events=events)


def measure(ctx, coordinates, *, step, t, tolerance_A):
    validate_context(ctx)
    tolerance_A = nonnegative(tolerance_A)
    if len(coordinates) != len(ctx['atoms']) or any(len(v) != 3 for v in coordinates):
        raise ValueError('COORDINATE_IDENTITY_LENGTH_MISMATCH')
    if any(not math.isfinite(float(x)) for xyz in coordinates for x in xyz):
        return dict(version=PROXY_VERSION, status='TECHNICAL_NA', reason='NONFINITE_COORDINATES', step=step, t=t, targets=None)
    states = {k: scope_status(ctx, k) for k in TARGETS}
    groups = {k: dict(nonbond=[], one_four=[], coordination=[]) for k in TARGETS}
    atoms = ctx['atoms']; heavy = [i for i, a in enumerate(atoms) if (element_number(a['element']) or 0) > 1]
    # Spatial cells keep full-protein CPU work bounded without allocating NxN.
    width = max(2 * max(a['radius_A'] for a in atoms), .001)
    cells = defaultdict(list)
    for i in heavy:
        cells[tuple(math.floor(float(x) / width) for x in coordinates[i])].append(i)
    distances = topology_distances(ctx); coordinated = {tuple(sorted(p)) for p in ctx['coordination_pairs']}
    for i in heavy:
        cell = tuple(math.floor(float(x) / width) for x in coordinates[i])
        for delta in itertools.product((-1, 0, 1), repeat=3):
            for j in cells.get(tuple(a+b for a,b in zip(cell, delta)), ()):
                if j <= i:
                    continue
                kind = target(atoms[i], atoms[j])
                if states[kind] is not None:
                    continue
                hops = distances.get((i, j))
                if hops in (1, 2):
                    continue
                d = math.dist(coordinates[i], coordinates[j])
                e = max(0., atoms[i]['radius_A'] + atoms[j]['radius_A'] - d - tolerance_A)
                if not e:
                    continue
                role = 'coordination' if (i,j) in coordinated else 'one_four' if hops == 3 else 'nonbond'
                pair = sorted([atoms[i]['id'], atoms[j]['id']])
                groups[kind][role].append(dict(event_id=json.dumps(pair, separators=(',', ':')), atom_ids=pair,
                    atom_indices=[i, j], step=step, t=t, distance_A=d, excess_A=e,
                    topological_distance=hops, interaction_class=role,
                    region='R5' if any(atoms[k].get('region') == 'R5' for k in (i,j)) else
                           'boundary' if any(atoms[k].get('region') == 'boundary' for k in (i,j)) else 'outside'))
    targets = {}
    for kind, group in groups.items():
        targets[kind] = dict(status='NA', reason=states[kind], absolute=None, one_four=None, coordination=None) if states[kind] else dict(
            status='MEASURED', reason=None, absolute=summary(group['nonbond']),
            one_four=summary(group['one_four']), coordination=summary(group['coordination']))
    return dict(version=PROXY_VERSION, context_version=CONTEXT_VERSION, status='MEASURED_WITH_COVERAGE',
        step=step, t=t, targets=targets, tolerance_A=tolerance_A, radius_source=ctx['radius_source'],
        topology_rule='Explicit covalent graph: exclude 1-2/1-3; 1-4 separate; declared coordination separate; never infer bonds by distance',
        chemistry_provenance=ctx['chemistry'],
        heavy_atoms_per_part={part:sum(atoms[i]['part']==part for i in heavy) for part in ('P','L')},
        H_policy='atomic_number>1; explicit H excluded, never silently heavy',
        scope='Heavy sphere overlap proxy only; not Probe, PB, hydrogen-bond typing, energy or swept-volume collision')


def path(ctx, frames, holo_coordinates, *, tolerance_A, schedule=None, epsilon_A=.002):
    """Fixed absolute quantities, separately named overlapping risk labels.

    schedule=None preserves all measurements and explicitly leaves deduction
    unconfigured. An explicit schedule supplies per-node weights for new,
    history and late labels; union uses max per event, never sums labels.
    """
    if not frames or [v['step'] for v in frames] != list(range(len(frames))):
        raise ValueError('ORDERED_COMPLETE_NODE_SEQUENCE_REQUIRED')
    times = [float(v['t']) for v in frames]
    if any(not math.isfinite(v) for v in times) or times != sorted(set(times)):
        raise ValueError('UNIQUE_INCREASING_EXPLICIT_TIMES_REQUIRED')
    epsilon_A = nonnegative(epsilon_A)
    if schedule is not None:
        if set(schedule) != {'new', 'history', 'late'} or any(len(w) != len(frames) for w in schedule.values()):
            raise ValueError('EXPLICIT_PER_NODE_SCHEDULE_REQUIRED')
        for ww in schedule.values():
            for w in ww:nonnegative(w)
    reference = measure(ctx, holo_coordinates, step=None, t=None, tolerance_A=tolerance_A)
    rows=[]; initial={}; minimum={}; peak={}; previous={}; repaired={}
    trajectory_NA=False
    for n, frame in enumerate(frames):
        row=measure(ctx, frame['coordinates'], step=frame['step'], t=frame['t'], tolerance_A=tolerance_A)
        row['risk_labels']={}
        if row['targets'] is None or reference['targets'] is None or trajectory_NA:
            trajectory_NA=True
            row['risk_status']='TECHNICAL_NA';rows.append(row);continue
        for kind in TARGETS:
            current=row['targets'][kind];ref=reference['targets'][kind]
            if current['status']!='MEASURED' or ref['status']!='MEASURED':
                row['risk_labels'][kind]=dict(status='NA', scheduled=None);continue
            events={v['event_id']:v for v in current['absolute']['events']}
            values={k:v['excess_A'] for k,v in events.items()}
            h={v['event_id']:v['excess_A'] for v in ref['absolute']['events']}
            if n==0:
                initial[kind]=dict(values);minimum[kind]=dict(values);peak[kind]=dict(values)
                previous[kind]=dict(values);repaired[kind]=set()
            labels={k:[] for k in ('first_appearance', 'new_or_worsened_vs_start_holo', 'above_history_min',
                                   'repair_then_rebound', 'late_residual_unscheduled', 'decreased_since_previous', 'resolved_since_previous')}
            union=[]
            for key,value in values.items():
                e=events[key]
                new=max(0.,value-max(initial[kind].get(key,0.),h.get(key,0.))-epsilon_A)
                hist=max(0.,value-max(minimum[kind].get(key,0.),h.get(key,0.))-epsilon_A)
                residual=max(0.,value-h.get(key,0.)-epsilon_A)
                for label,x in [('new_or_worsened_vs_start_holo',new),('above_history_min',hist),
                                ('repair_then_rebound',hist if key in repaired[kind] else 0.),('late_residual_unscheduled',residual)]:
                    if x>0:labels[label].append(dict(e, excess_A=x))
                if key not in peak[kind]:labels['first_appearance'].append(e)
                if previous[kind].get(key,0.)>value+epsilon_A:
                    labels['decreased_since_previous'].append(dict(e, excess_A=previous[kind][key]-value))
                if schedule is not None:
                    cost=max(new*schedule['new'][n],hist*schedule['history'][n],residual*schedule['late'][n])
                    if cost:union.append(dict(e, excess_A=cost))
            for key,value in previous[kind].items():
                if key not in values:
                    labels['resolved_since_previous'].append(dict(event_id=key, step=frame['step'],t=frame['t'],excess_A=value))
            row['risk_labels'][kind]=dict(status='MEASURED', labels={k:summary(v) for k,v in labels.items()},
                categories_overlap=True, scheduled=summary(union) if schedule is not None else None,
                schedule_status='EXPLICIT' if schedule is not None else 'PENDING_PARAMETERS_NOT_ZERO',
                unit='Angstrom of proxy excess; label union=max per event')
            for key in set(peak[kind])|set(values):
                value=values.get(key,0.)
                if value<peak[kind].get(key,value)-epsilon_A:repaired[kind].add(key)
                minimum[kind][key]=min(minimum[kind].get(key,0.),value)
                peak[kind][key]=max(peak[kind].get(key,0.),value)
            previous[kind]=values
        rows.append(row)
    return dict(version=PROXY_VERSION, states=rows, reference=reference, schedule=schedule,
        absolute_independent_of_schedule=True, no_real_physical_time_or_OT_claim=True)
