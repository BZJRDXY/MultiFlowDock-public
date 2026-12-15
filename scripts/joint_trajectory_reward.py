"""Research-only A/B arithmetic; one shared measurement contract, no model.

RLOO arithmetic reuses the existing project rule / TRL v0.19.1 (not PPO/KL).
Flat-bottom geometry measurements are supplied by the shared native/INPUT
adapter, following OpenFold's separation of length/angles/masks, not atom14.
Budget arithmetic is baseline-relative, not CPO/CVaR or a safety guarantee.
"""
import math


AXES=('L','B5','BO','X','SC','IA','IB','G','CPP','CPL','CLL')
DEFAULT=dict(version='reward_AB_candidate_v4_joint_jump_scope',success_bonus=.5,tau=.20,
    collision_weights=[.4,.4,.2],budget_collision_weights=[.4,.4,.2],
    B_penalty_kernel='rational',B_penalty_cap=.75,unbudgeted_path_pressure=.25,
    change_reason='v2 removes mandatory S2 dominance; .5 permits severe-damage boundary reversal. Hierarchy preserves collision total weight; rational bounded penalty retains more tail separation than the old exponential, both saturation diagnostics retained. Provisional until R1 calibration.')


def unit(value,name):
    if value is None:raise ValueError('UNDEFINED_MEASUREMENT:'+name)
    value=float(value)
    if not math.isfinite(value) or not -1e-10<=value<=1+1e-10:raise ValueError('OUT_OF_UNIT_RANGE:'+name)
    return min(1.,max(0.,value))


def risk_summary(values,count,nu_count,nu_severity,*,weights=(.4,.3,.3),K=3):
    """Identity-fixed pure-improvement monotone count/sum/fixed-K tail."""
    vv=[unit(v,'severity') for v in values]
    if count<0 or nu_count<=0 or nu_severity<=0 or K<1:raise ValueError('BAD_RISK_SCALE')
    count_term=-math.expm1(-count/nu_count);S=math.fsum(vv);severity=S/(nu_severity+S);tail=math.fsum(sorted(vv,reverse=True)[:K])/K
    return dict(count=count,sum_severity=S,nu_count=nu_count,nu_severity=nu_severity,topK=sorted(vv,reverse=True)[:K],K=K,
        Count=count_term,Severity=severity,Tail=tail,F=math.fsum(w*v for w,v in zip(weights,[count_term,severity,tail])))


def softmin(values,tau=.2,weights=None):
    z=[unit(v,'quality') for v in values]
    if not z or tau<=0:raise ValueError('BAD_SOFTMIN')
    weights=[1/len(z)]*len(z) if weights is None else list(weights)
    if len(weights)!=len(z) or min(weights)<0 or abs(sum(weights)-1)>1e-10:raise ValueError('BAD_GROUP_WEIGHTS')
    m=min(z);partition=math.fsum(w*math.exp(-(v-m)/tau) for w,v in zip(weights,z));return m-tau*math.log(partition)


def bottleneck(values,tau=.2,weights=None):
    z=list(values);weights=weights if weights is not None else [1/len(z)]*len(z)
    return .35*math.fsum(w*v for w,v in zip(weights,z))+.65*softmin(z,tau,weights)


def budget_step(risks,b,d,lambdas,*,eta=.1,maximum=4.):
    """Use H=UID-equal mean of per-trajectory excess for penalty and update."""
    keys=list(lambdas);H={}
    for k in keys:
        by_UID=risks[k]
        if not by_UID or any(not v for v in by_UID):raise ValueError('EMPTY_FIXED_BUDGET_POPULATION')
        H[k]=math.fsum(math.fsum(max(0.,unit(p,k)-b[k]) for p in vv)/len(vv) for vv in by_UID)/len(by_UID)
    updated={k:min(maximum,max(0.,lambdas[k]+eta*(H[k]-d[k]))) for k in keys}
    return dict(H=H,lambdas_next=updated,same_statistic_as_penalty=True,not_CPO_or_CVaR=True)


def path_penalty(u,cap=.75,kernel='rational'):
    if u<0 or cap<=0:raise ValueError('BAD_NONNEGATIVE_EXCESS')
    if kernel=='exponential':return cap*(-math.expm1(-u/cap))
    if kernel=='rational':return cap*u/(cap+u)
    raise ValueError('UNKNOWN_PENALTY_KERNEL')


def collision_process(curves,weights,*,constant_classes=()):
    """One time/type tail for A; separate class costs for B budgets."""
    classes=['PP','PL','LL'];cw=[.4,.4,.2]
    if any(k not in classes for k in constant_classes):raise ValueError('UNKNOWN_CONSTANT_COLLISION_CLASS')
    if not weights or min(weights)<0 or sum(weights)<=0 or any(len(curves[k])!=len(weights) for k in classes):raise ValueError('BAD_FIXED_PROCESS_CURVE')
    z={k:[unit(v,'process_'+k) for v in curves[k]] for k in classes}
    for k in constant_classes:z[k]=[0.]*len(weights)
    mean=lambda v:math.fsum(w*x for w,x in zip(weights,v))/math.fsum(weights)
    result={'Pc'+k:.6*mean(z[k])+.4*max(z[k]) for k in classes}
    mixed=[math.fsum(w*z[k][t] for k,w in zip(classes,cw)) for t in range(len(weights))]
    result['Pc_joint']=.6*mean(mixed)+.4*max(v for values in z.values() for v in values)
    return result


def gated_jump(movement,q95,scale,damage,pose_worsening_A):
    if min(movement,q95,pose_worsening_A)<0 or scale<=0:raise ValueError('BAD_JUMP_UNITS_OR_SCALE')
    gate=min(1.,max(unit(damage,'local_damage'),pose_worsening_A/1.))
    excess=min(1.,max(0.,movement-q95)/scale)
    return dict(risk=excess*gate,gate=gate,movement_excess=excess)


def rewards(axes,S2,*,path=None,budgets=None,lambdas=None,hard_invalid=False,config=None,constant_risk_axes=()):
    cfg=DEFAULT if config is None else config
    if hard_invalid:return dict(RA=-2.,RB=-2.,hard_invalid=True,status='DEFINED_GENERATED_INVALID')
    x={k:unit(axes.get(k),k) for k in AXES}
    raw_axes=dict(x)
    if any(k not in ['G','CPP','CPL','CLL'] for k in constant_risk_axes):raise ValueError('UNPROVED_CONSTANT_QUALITY_SCOPE')
    for k in constant_risk_axes:x[k]=0. # proven INPUT-fixed constant removed before nonlinear mixing, not NA fill
    cw=cfg['collision_weights'];C=math.fsum(w*x[k] for w,k in zip(cw,['CPP','CPL','CLL']))
    QA=math.fsum(w*x[k] for w,k in zip([.28,.25,.15,.12,.05,.15],['L','B5','BO','X','SC','IA']))
    VA=.45*x['G']+.35*C+.20*max(x['G'],x['CPP'],x['CPL'],x['CLL'])
    # One fixed collision group outside; independent risks and weakest class
    # remain inside. Splitting3 axes cannot silently triple outer weight.
    Cquality=bottleneck([1-x[k] for k in ['CPP','CPL','CLL']],cfg['tau'],cw)
    z=[x[k] for k in ['L','B5','BO','X','SC','IB']]+[1-x['G'],Cquality]
    QB=bottleneck(z,cfg['tau']);RTA=cfg['success_bonus']*int(S2)+3*QA-VA;RTB=cfg['success_bonus']*int(S2)+3*QB
    result=dict(RT_A=RTA,RT_B=RTB,RA=None,RB=None,QA=QA,QB=QB,VA=VA,C=C,Cquality=Cquality,B_groups=z,raw_axes=raw_axes,sensitive_axes=x,proved_constant_risk_axes=list(constant_risk_axes),
        status='TERMINAL_ONLY_PATH_UNAVAILABLE',hard_invalid=False,scope='Research proxy, no training/deployment result.')
    if path is None:return result
    p={k:unit(path.get(k),k) for k in ['Pg','PcPP','PcPL','PcLL','Pj']}
    # A's joint collision process must come from the original time curves.
    # The three separately compressed class risks do not determine it.
    Pc=unit(path.get('Pc_joint'),'Pc_joint')
    PA=.45*p['Pg']+.45*Pc+.10*p['Pj']
    if budgets is None or lambdas is None:raise ValueError('PATH_BUDGET_CALIBRATION_UNAVAILABLE')
    excess={k:max(0.,p[k]-unit(budgets[k],'budget_'+k)) for k in p}
    weights=dict(Pg=1.,Pj=1.,**dict(zip(['PcPP','PcPL','PcLL'],cfg['budget_collision_weights'])))
    controlled=math.fsum(weights[k]*float(lambdas[k])*excess[k] for k in p)
    # Counterexample: M0 budgets can be high, so a persistently bad path can
    # be under budget. A fixed unbudgeted residual-pressure term keeps a
    # direction below the budget; controller H still measures excess only.
    residual_pressure=cfg.get('unbudgeted_path_pressure',0.)*max(p.values())
    u=controlled+residual_pressure;EB=path_penalty(u,cfg['B_penalty_cap'],cfg['B_penalty_kernel'])
    result.update(RA=RTA-.5*PA,RB=RTB-EB,PA=PA,Pc_joint=Pc,EB=EB,EB_uncompressed=u,EB_controlled_excess=controlled,EB_unbudgeted_residual_pressure=residual_pressure,
        absolute_raw_tail_remains_separate_not_chemical_safety_certificate=True,budget_excess=excess,penalty_axis_weights=weights,status='DEFINED_COMPLETE_RETURN')
    return result


def rloo(values):
    if len(values)<2 or any(v is None or not math.isfinite(v) for v in values):raise ValueError('UNDEFINED_GROUP_RETURN')
    return [v-(math.fsum(values)-v)/(len(values)-1) for v in values]
