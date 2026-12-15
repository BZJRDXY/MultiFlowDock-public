class DataV2CandidateError(RuntimeError):
    """Base error for the isolated Data V2 candidate path."""


class ContractError(DataV2CandidateError):
    """Raised when an artifact or manifest violates the candidate contract."""


class ProtectedKeyCollisionError(ContractError):
    """Raised when two artifacts claim the same protected output key."""


class ArtifactIntegrityError(ContractError):
    """Raised when content hashes or dependency identities do not match."""


class SourceDiscoveryError(DataV2CandidateError):
    """Raised only by strict callers after a discovery reason code is produced."""

