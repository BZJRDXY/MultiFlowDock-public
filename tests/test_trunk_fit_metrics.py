from tools.trunk_fit_metrics import summarize_fit


def fixture():
    return dict(center_target_error_A=.1,support_excess_CE=.001,GT8_weight_mass=.99,
        broad_budget_normalized_recall=1.,geometry={'global':dict(KL=.001,in_range_MAE_A=.1)})


def test_joint_gate_requires_all_metrics_not_only_center():
    a=fixture();assert summarize_fit([a])['joint_diagnostic_gate']
    b=fixture();b['geometry']['global']['KL']=1.
    assert not summarize_fit([a,b])['joint_diagnostic_gate']
    b=fixture();b['broad_budget_normalized_recall']=.9
    assert not summarize_fit([a,b])['joint_diagnostic_gate']
    b=fixture();b['center_target_error_A']=1.1
    assert not summarize_fit([a,b])['joint_diagnostic_gate']


def test_missing_geometry_does_not_become_zero():
    a=fixture();a['geometry']['global']['KL']=None
    s=summarize_fit([a]);assert s['global_KL_mean'] is None and not s['joint_diagnostic_gate']
