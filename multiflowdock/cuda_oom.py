"""CUDA OOM spelling shared by the Dynamic trainer and recovery wrapper."""

OOM_MARKERS = (
    "cuda out of memory",
    "cuda error: out of memory",
    "torch.outofmemoryerror",
    "outofmemoryerror: cuda",
    "[dynamic_v2_oom]",
)


def is_cuda_oom_message(message: object) -> bool:
    return any(marker in str(message).lower() for marker in OOM_MARKERS)
