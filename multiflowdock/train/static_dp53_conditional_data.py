"""Input-only symmetry checks gated by a reviewed UID/build reference policy."""
from .static_dp53_data import BoundedDP53Data
from multiflowdock.models.pocket_instance_readout import detect_strict_c2, InstanceReadoutConfig


class ConditionalDP53Data(BoundedDP53Data):
    def __init__(self, *args, equivalent_samples, **kwargs):
        super().__init__(*args, **kwargs)
        self.equivalent_samples = equivalent_samples
        self._symmetries = {}
        if not set(equivalent_samples).issubset({r['UID'] for r in self.rows}):
            raise ValueError('CONDITIONAL_POLICY_UID_NOT_IN_PANEL')

    def forward_inputs(self, index):
        kwargs, topology = super().forward_inputs(index)
        row = self.rows[index]
        if row['UID'] in self.equivalent_samples:
            if row['build_uid'] != self.equivalent_samples[row['UID']]:
                raise ValueError('CONDITIONAL_REVIEWED_BUILD_CHANGED')
            if index not in self._symmetries:
                raw = self._future(index).result()[0].inputs
                check = detect_strict_c2(raw, InstanceReadoutConfig())
                if check.status != 'STRICT_INPUT_C2':
                    raise ValueError('CONDITIONAL_INPUT_EQUIVALENCE_FAILED:'+check.status)
                self._symmetries[index] = check.permutation.to(self.device)
            kwargs['instance_permutation'] = self._symmetries[index]
        return kwargs, topology
