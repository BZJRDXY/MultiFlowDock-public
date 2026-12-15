"""Legacy scalar + binary type architecture with consistent sigma readout."""
from .terminal_affinity_scorer import TerminalAffinityValueScorer

SCHEMA = 'coflowdock_terminal_affinity_pdbid_typed_v2'
TYPE_CLASSES = ('Kd_Ki_like', 'IC50_like')


class TerminalAffinityTypedScorer(TerminalAffinityValueScorer):
    """Preserve all legacy parameters; sigma matches the log-sigma NLL."""
    def _readout(self, body):
        out = super()._readout(body)
        out['affinity_sigma'] = out['affinity_log_sigma'].exp()
        return out
