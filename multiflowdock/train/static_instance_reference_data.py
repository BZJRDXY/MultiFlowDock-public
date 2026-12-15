"""Same blind forward inputs, version-bound instance references only in loss."""
from .static_dp53_conditional_data import ConditionalDP53Data
from .static_instance_policy import validate_input_policy


class InstanceReferenceData(ConditionalDP53Data):
    def __init__(self,*args,instance_reference_policies,**kwargs):
        if kwargs.get('equivalent_samples'):
            raise ValueError('GENERAL_REFERENCE_POLICY_CANNOT_MIX_LEGACY_C2_WHITELIST')
        super().__init__(*args,**kwargs)
        if not set(instance_reference_policies).issubset({r['UID'] for r in self.rows}):
            raise ValueError('INSTANCE_REFERENCE_POLICY_UID_OUTSIDE_PANEL')
        self.instance_reference_policies=instance_reference_policies
        self._validated_reference_policies={}

    def reference_policy(self,index):
        row=self.rows[index]
        if row['UID'] not in self.instance_reference_policies:return None
        if index not in self._validated_reference_policies:
            raw=self._future(index).result()[0].inputs  # INPUT_ONLY, never TARGET.
            self._validated_reference_policies[index]=validate_input_policy(
                self.instance_reference_policies[row['UID']],raw,row)
        return self._validated_reference_policies[index]

    def loss_inputs(self,index):
        legacy,inputs,targets=super().loss_inputs(index)
        policy=self.reference_policy(index)
        if policy is not None: inputs=dict(inputs,_loss_instance_references=policy)
        return legacy,inputs,targets

    def diagnostic_seeds(self,index,seed):
        """Optional frozen-eval queries; INPUT maps only, never target seeds."""
        policy=self.reference_policy(index)
        if policy is None:return []
        seen={seed};queries=[]
        for entry in policy['entries'][1:]:
            mapped=entry['source_to_instance'][seed]
            if mapped not in seen:
                queries.append((entry['id'],int(mapped)));seen.add(mapped)
        return queries
