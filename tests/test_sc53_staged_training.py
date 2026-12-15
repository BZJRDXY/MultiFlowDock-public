from scripts.train_static_sc53_convergence10 import diagnostic_phase,staged_plateau


def test_warmup_has_finite_end_and_full_training_is_not_skipped():
    assert [diagnostic_phase('STAGED',x,5) for x in range(8)]==['B']*5+['C']*3
    assert diagnostic_phase('B',99)=='B' and diagnostic_phase('C',0)=='C'


def test_plateau_does_not_mix_warmup_and_full_objectives():
    def row(ep,phase='C',index=0):
        return dict(epoch=ep,phase=phase,objective_mean=2.,unique_top1_n=10,
            selected_error_mean_A=8.,role_F2_mean=.6,context_F2_mean=.7,
            selected_indices={str(i):index for i in range(10)},
            selected_centers={str(i):[float(i),0.,0.] for i in range(10)})
    assert not staged_plateau([row(5,'B'),row(6),row(7),row(8)])
    # Candidate enumeration may change without changing the physical result.
    assert staged_plateau([row(6,index=0),row(7,index=2),row(8,index=8),row(9,index=4)])
