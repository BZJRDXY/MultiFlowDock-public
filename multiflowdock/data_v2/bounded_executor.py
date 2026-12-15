from __future__ import annotations

import multiprocessing as mp
import os
import queue
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


BOUNDED_EXECUTOR_CONTRACT = "coflowdock-data-v2-bounded-executor-v1"


def _worker_main(
    worker_token: str,
    command_queue: Any,
    event_queue: Any,
    max_tasks_per_worker: int,
    worker_callable: Callable[..., Any],
    worker_initializer: Callable[[Any], Any] | None,
    worker_resource: Any,
) -> None:
    try:
        worker_state = (
            worker_initializer(worker_resource)
            if worker_initializer is not None
            else None
        )
    except Exception as exc:
        event_queue.put(("init_error", worker_token, "", f"{type(exc).__name__}:{exc}"))
        command_queue.get()  # Drain the first queued task, then await acknowledgement.
        command_queue.get()
        return
    completed = 0
    while True:
        item = command_queue.get()
        if item is None:
            return
        task_id, payload = item
        task_id = str(task_id)
        event_queue.put(("start", worker_token, task_id, "START"))

        def emit_stage(stage: str) -> None:
            event_queue.put(("stage", worker_token, task_id, str(stage)))

        try:
            if worker_initializer is None:
                value = worker_callable(payload, stage_callback=emit_stage)
            else:
                value = worker_callable(
                    payload,
                    worker_state=worker_state,
                    stage_callback=emit_stage,
                )
            envelope = {"status": "OK", "value": value}
        except Exception as exc:  # noqa: BLE001 - error is data in an audit supervisor
            envelope = {
                "status": "ERROR",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        completed += 1
        recycle = bool(
            max_tasks_per_worker > 0 and completed >= max_tasks_per_worker
        )
        event_queue.put(("result", worker_token, task_id, (envelope, recycle)))
        if recycle:
            # Keep the worker alive until the supervisor acknowledges the final
            # result. This avoids the Queue feeder/process-exit race that the
            # historical AIDocking supervisor already encountered.
            shutdown = command_queue.get()
            if shutdown is not None:
                raise RuntimeError("BOUNDED_WORKER_RECYCLE_EXPECTED_SENTINEL")
            return


def run_bounded_tasks(
    tasks: Sequence[tuple[str, Any]],
    *,
    worker_callable: Callable[..., Any],
    workers: int,
    sample_timeout_sec: float,
    supervisor_poll_sec: float = 1.0,
    terminate_grace_sec: float = 5.0,
    max_tasks_per_worker: int = 250,
    progress_every: int = 50,
    progress_label: str = "BOUNDED",
    abnormal_cleanup: Callable[[Any, int, str], None] | None = None,
    worker_initializer: Callable[[Any], Any] | None = None,
    worker_resources: Sequence[Any] | None = None,
    start_method: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run bounded persistent workers with timeout, crash and recycle control.

    ``worker_callable`` must be a module-level picklable callable accepting
    ``(payload, *, stage_callback=...)``.  When ``worker_initializer`` is
    provided, it is called exactly once per worker with that worker's stable
    resource slot and the callable additionally receives
    ``worker_state=<initializer result>``.  This lets GPU-backed callers keep
    one expensive model resident per worker without creating a second
    supervisor.  Defaults preserve the historical CPU-worker behavior.

    Results are returned as envelopes so callers can preserve their own
    domain-specific success/error semantics.
    """

    ids = [str(task_id) for task_id, _ in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("BOUNDED_EXECUTOR_DUPLICATE_TASK_ID")
    if not tasks:
        return {}, {
            "contract": BOUNDED_EXECUTOR_CONTRACT,
            "timeout_n": 0,
            "worker_crash_n": 0,
            "worker_recycle_n": 0,
        }

    timeout = float(sample_timeout_sec)
    if timeout <= 0:
        raise ValueError("sample_timeout_sec must be > 0")
    poll = max(0.05, float(supervisor_poll_sec))
    grace = max(0.0, float(terminate_grace_sec))
    worker_n = min(max(1, int(workers)), len(tasks))
    recycle_after = max(0, int(max_tasks_per_worker))
    resources = list(worker_resources or [])
    if worker_initializer is None and resources:
        raise ValueError("BOUNDED_EXECUTOR_RESOURCES_REQUIRE_INITIALIZER")
    if worker_initializer is not None:
        if len(resources) != worker_n:
            raise ValueError(
                "BOUNDED_EXECUTOR_WORKER_RESOURCE_COUNT_MISMATCH:"
                f"workers={worker_n}:resources={len(resources)}"
            )
    else:
        resources = [None] * worker_n
    method = str(start_method or ("spawn" if os.name == "nt" else "fork"))
    ctx = mp.get_context(method)
    event_queue = ctx.Queue()
    slots: dict[str, dict[str, Any]] = {}
    results: dict[str, dict[str, Any]] = {}
    next_task = 0
    timeout_n = 0
    crash_n = 0
    recycle_n = 0
    started = time.monotonic()
    last_heartbeat = started

    def stop_process(slot: Mapping[str, Any], *, force: bool) -> None:
        process = slot["process"]
        if force and process.is_alive():
            process.terminate()
        process.join(timeout=grace)
        if process.is_alive():
            kill = getattr(process, "kill", None)
            if callable(kill):
                kill()
            else:
                process.terminate()
            process.join(timeout=max(grace, 0.1))
        try:
            slot["queue"].close()
            slot["queue"].join_thread()
        except Exception:
            pass

    def spawn_worker(resource_slot: int, resource: Any) -> dict[str, Any]:
        token = uuid.uuid4().hex
        command_queue = ctx.Queue(maxsize=1)
        process = ctx.Process(
            target=_worker_main,
            args=(
                token,
                command_queue,
                event_queue,
                recycle_after,
                worker_callable,
                worker_initializer,
                resource,
            ),
            daemon=False,
        )
        process.start()
        slot = {
            "token": token,
            "process": process,
            "queue": command_queue,
            "task_id": "",
            "payload": None,
            "started_at": 0.0,
            "stage": "IDLE",
            "resource_slot": int(resource_slot),
            "resource": resource,
        }
        slots[token] = slot
        return slot

    def assign(slot: dict[str, Any]) -> bool:
        nonlocal next_task
        if next_task >= len(tasks):
            slot["queue"].put(None)
            slot["stage"] = "STOPPING"
            return False
        task_id, payload = tasks[next_task]
        next_task += 1
        task_id = str(task_id)
        slot["task_id"] = task_id
        slot["payload"] = payload
        slot["started_at"] = time.monotonic()
        slot["stage"] = "QUEUED"
        slot["queue"].put((task_id, payload))
        return True

    try:
        for resource_slot, resource in enumerate(resources):
            assign(spawn_worker(resource_slot, resource))
        while len(results) < len(tasks):
            events: list[tuple[Any, ...]] = []
            try:
                events.append(event_queue.get(timeout=poll))
            except queue.Empty:
                pass
            while True:
                try:
                    events.append(event_queue.get_nowait())
                except queue.Empty:
                    break

            for kind, token, task_id, payload in events:
                slot = slots.get(str(token))
                if kind == "init_error" and slot is not None:
                    raise RuntimeError(f"BOUNDED_WORKER_INITIALIZATION_FAILED:{payload}")
                if slot is None or str(slot.get("task_id", "")) != str(task_id):
                    continue
                if kind == "start":
                    slot["started_at"] = time.monotonic()
                    slot["stage"] = str(payload)
                    continue
                if kind == "stage":
                    slot["stage"] = str(payload)
                    continue
                if kind != "result":
                    continue
                envelope, recycle = payload
                results[str(task_id)] = dict(envelope)
                slot["task_id"] = ""
                slot["payload"] = None
                slot["stage"] = "IDLE"
                completed = len(results)
                if completed % max(1, int(progress_every)) == 0 or completed == len(tasks):
                    print(
                        f"[{progress_label}_PROGRESS] "
                        f"completed={completed}/{len(tasks)} workers={worker_n} "
                        f"timeouts={timeout_n} crashes={crash_n} recycles={recycle_n} "
                        f"elapsed_sec={time.monotonic() - started:.1f}",
                        flush=True,
                    )
                if bool(recycle):
                    recycle_n += 1
                    resource_slot = int(slot["resource_slot"])
                    resource = slot["resource"]
                    slot["queue"].put(None)
                    stop_process(slot, force=False)
                    slots.pop(str(token), None)
                    if next_task < len(tasks):
                        assign(spawn_worker(resource_slot, resource))
                else:
                    assign(slot)

            now = time.monotonic()
            if now - last_heartbeat >= 30.0:
                active = [f"{s['process'].pid}:{s['stage']}" for s in slots.values() if s['task_id']]
                print(f"[{progress_label}_HEARTBEAT] completed={len(results)}/{len(tasks)} "
                      f"elapsed_sec={now - started:.1f} active={active}", flush=True)
                last_heartbeat = now
            for token, slot in list(slots.items()):
                task_id = str(slot.get("task_id", ""))
                process = slot["process"]
                if task_id and now - float(slot["started_at"]) >= timeout:
                    timeout_n += 1
                    stage = str(slot.get("stage", "UNKNOWN"))
                    payload = slot.get("payload")
                    worker_pid = int(process.pid or -1)
                    stop_process(slot, force=True)
                    if abnormal_cleanup is not None and payload is not None:
                        abnormal_cleanup(payload, worker_pid, "timeout")
                    resource_slot = int(slot["resource_slot"])
                    resource = slot["resource"]
                    slots.pop(token, None)
                    results[task_id] = {
                        "status": "TIMEOUT",
                        "error_type": "TimeoutError",
                        "error": (
                            "BOUNDED_SAMPLE_TIMEOUT:"
                            f"stage={stage}:timeout_sec={timeout:g}"
                        ),
                        "stage": stage,
                    }
                    if next_task < len(tasks):
                        assign(spawn_worker(resource_slot, resource))
                    continue
                if not process.is_alive() and task_id and task_id not in results:
                    crash_n += 1
                    exitcode = process.exitcode
                    payload = slot.get("payload")
                    worker_pid = int(process.pid or -1)
                    stop_process(slot, force=False)
                    if abnormal_cleanup is not None and payload is not None:
                        abnormal_cleanup(payload, worker_pid, "worker_exit")
                    resource_slot = int(slot["resource_slot"])
                    resource = slot["resource"]
                    slots.pop(token, None)
                    results[task_id] = {
                        "status": "WORKER_CRASH",
                        "error_type": "RuntimeError",
                        "error": (
                            "BOUNDED_WORKER_EXITED:"
                            f"stage={slot.get('stage', 'UNKNOWN')}:exitcode={exitcode}"
                        ),
                        "stage": str(slot.get("stage", "UNKNOWN")),
                        "exitcode": exitcode,
                    }
                    if next_task < len(tasks):
                        assign(spawn_worker(resource_slot, resource))

        return results, {
            "contract": BOUNDED_EXECUTOR_CONTRACT,
            "sample_timeout_sec": timeout,
            "supervisor_poll_sec": poll,
            "terminate_grace_sec": grace,
            "max_tasks_per_worker": recycle_after,
            "timeout_n": timeout_n,
            "worker_crash_n": crash_n,
            "worker_recycle_n": recycle_n,
            "worker_n": worker_n,
            "start_method": method,
            "worker_initializer_enabled": bool(worker_initializer is not None),
        }
    finally:
        for slot in list(slots.values()):
            payload = slot.get("payload")
            worker_pid = int(slot["process"].pid or -1)
            try:
                if slot["process"].is_alive():
                    slot["queue"].put_nowait(None)
            except Exception:
                pass
            stop_process(slot, force=True)
            if abnormal_cleanup is not None and payload is not None:
                try:
                    abnormal_cleanup(payload, worker_pid, "supervisor_abort")
                except Exception:
                    # Cleanup evidence must never replace the original
                    # supervisor exception or interruption.
                    pass
        try:
            event_queue.close()
            event_queue.join_thread()
        except Exception:
            pass
