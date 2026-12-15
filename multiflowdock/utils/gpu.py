from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class GPUInfo:
    index: int
    mem_total_mb: int
    mem_used_mb: int
    util: int


def query_nvidia_smi() -> List[GPUInfo]:
    """Return basic GPU utilization info via nvidia-smi.

    If nvidia-smi is unavailable, returns [].
    """
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.STDOUT,
            text=True,
        )
    except Exception:
        return []

    infos: List[GPUInfo] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            idx = int(parts[0])
            mt = int(parts[1])
            mu = int(parts[2])
            util = int(parts[3])
            infos.append(GPUInfo(index=idx, mem_total_mb=mt, mem_used_mb=mu, util=util))
        except Exception:
            continue
    return infos


def pick_free_gpus(
    max_gpus: int = 8,
    mem_used_max_mb: int = 2000,
    util_max: int = 10,
    min_free_mem_mb: int = 0,
) -> List[int]:
    """Pick GPUs that look idle based on nvidia-smi.

    Heuristic thresholds are configurable. Returns [] if nvidia-smi is missing.

    Args:
        max_gpus: maximum number of devices to return.
        mem_used_max_mb: legacy filter; device passes if used memory <= threshold.
        util_max: device passes if utilization <= threshold.
        min_free_mem_mb: alternative filter; device passes if (total-used) >= threshold.
            If >0, this filter is applied in addition to the others.
    """
    infos = query_nvidia_smi()
    if not infos:
        return []
    free = []
    for g in infos:
        if g.util > util_max:
            continue
        if g.mem_used_mb > mem_used_max_mb:
            continue
        if min_free_mem_mb and (g.mem_total_mb - g.mem_used_mb) < min_free_mem_mb:
            continue
        free.append(g.index)
    return free[: max(1, max_gpus)]


def set_cuda_visible_devices(gpu_ids: List[int]) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_ids)
