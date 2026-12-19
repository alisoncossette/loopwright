"""Fault-tolerant pool of rollout worker processes.

Failure model handled:
  * worker crash (segfault, OOM-kill, os._exit)    -> detected via dead process / EOF
  * worker hang (deadlocked sim, stuck network)    -> detected via per-task deadline
  * task error (exception, envd unreachable)       -> reported by the worker

In every case the task is re-dispatched, up to ``max_attempts``. A failed
worker is replaced by a warm standby process (``rollout.spares``) that has
already paid interpreter start-up and imports, so recovery doesn't stall on a
cold boot; a new spare boots in the background. Each worker
has its own pipe, so a worker dying mid-write can only corrupt its own channel,
which is discarded on respawn. Because tasks are idempotent, a late duplicate
result is simply ignored.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import time
from collections import deque
from dataclasses import dataclass
from multiprocessing.connection import wait

from ..config import Config
from .worker import worker_main

log = logging.getLogger("loopwright.pool")


class RolloutFailure(RuntimeError):
    pass


@dataclass
class _Worker:
    wid: int
    proc: mp.Process
    conn: object
    inflight: tuple[int, int, float] | None = None   # (task_idx, attempt, start_time)


@dataclass
class PoolStats:
    restarts: int = 0
    retries: int = 0
    timeouts: int = 0
    crashes: int = 0
    errors: int = 0
    duplicates_ignored: int = 0
    spares_promoted: int = 0
    recovery_s: list = None  # failure detected -> re-run task's result received

    def __post_init__(self):
        self.recovery_s = []

    def snapshot_and_reset(self) -> dict:
        out = {
            "restarts": self.restarts, "retries": self.retries, "timeouts": self.timeouts,
            "crashes": self.crashes, "errors": self.errors, "duplicates_ignored": self.duplicates_ignored,
            "spares_promoted": self.spares_promoted,
            "mean_recovery_s": sum(self.recovery_s) / len(self.recovery_s) if self.recovery_s else 0.0,
        }
        self.__init__()
        return out


class RolloutPool:
    def __init__(self, cfg: Config, obs_dim: int, act_dim: int):
        self.cfg = cfg
        self.rc = cfg.rollout
        self.worker_cfg = {**cfg.to_dict(), "obs_dim": obs_dim, "act_dim": act_dim}
        self.ctx = mp.get_context("spawn")
        self.workers: dict[int, _Worker] = {}
        self.spares: list[_Worker] = []
        self._next_proc = 0
        self.stats = PoolStats()
        for wid in range(self.rc.workers):
            self.workers[wid] = self._start(wid)
        for _ in range(self.rc.spares):
            self.spares.append(self._start(-1))

    # ---------------------------------------------------------------- lifecycle
    def _start(self, wid: int) -> _Worker:
        parent, child = self.ctx.Pipe(duplex=True)
        self._next_proc += 1
        proc = self.ctx.Process(target=worker_main, args=(self._next_proc, child, self.worker_cfg), daemon=True,
                                name=f"rollout-{self._next_proc}")
        proc.start()
        child.close()
        return _Worker(wid, proc, parent)

    @staticmethod
    def _stop(w: _Worker) -> None:
        if w.proc.is_alive():
            w.proc.kill()
        w.proc.join(timeout=5)
        try:
            w.conn.close()
        except OSError:
            pass

    def _respawn(self, w: _Worker, reason: str) -> None:
        self._stop(w)
        self.stats.restarts += 1
        live = [s for s in self.spares if s.proc.is_alive()]
        if live:
            spare = live[0]
            self.spares.remove(spare)
            spare.wid = w.wid
            self.workers[w.wid] = spare
            self.spares.append(self._start(-1))   # boots in the background
            self.stats.spares_promoted += 1
            log.warning("replaced worker %d with warm spare (%s)", w.wid, reason)
        else:
            self.workers[w.wid] = self._start(w.wid)
            log.warning("respawned worker %d cold (%s)", w.wid, reason)

    def _check_spares(self) -> None:
        for s in list(self.spares):
            if not s.proc.is_alive():
                self._stop(s)
                self.spares.remove(s)
                self.spares.append(self._start(-1))

    def close(self) -> None:
        everyone = list(self.workers.values()) + self.spares
        for w in everyone:
            try:
                w.conn.send(None)
            except (BrokenPipeError, OSError):
                pass
        for w in everyone:
            w.proc.join(timeout=5)
            if w.proc.is_alive():
                w.proc.kill()
                w.proc.join()
        self.workers.clear()
        self.spares.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------------------------------------------------------------- scheduling
    def collect(self, tasks: list[dict]) -> list[dict]:
        """Run tasks, returning results in task order. Blocks until all succeed."""
        n = len(tasks)
        results: list[dict | None] = [None] * n
        attempts = [0] * n
        pending = deque(range(n))
        remaining = n
        failed_at: dict[int, float] = {}

        def requeue(idx: int, why: str) -> None:
            if results[idx] is not None:
                return
            attempts[idx] += 1
            self.stats.retries += 1
            failed_at.setdefault(idx, time.monotonic())
            if attempts[idx] >= self.rc.max_attempts:
                raise RolloutFailure(f"task {idx} failed {attempts[idx]} times; last: {why}")
            pending.appendleft(idx)

        while remaining:
            # 1. dispatch to idle workers
            for w in self.workers.values():
                if w.inflight is None and pending:
                    idx = pending.popleft()
                    task = {**tasks[idx], "task_id": idx, "attempt": attempts[idx]}
                    try:
                        w.conn.send(task)
                        w.inflight = (idx, attempts[idx], time.monotonic())
                    except (BrokenPipeError, OSError):
                        pending.appendleft(idx)
                        self.stats.crashes += 1
                        self._respawn(w, "pipe broken on send")
                        break  # self.workers changed; restart the dispatch pass

            # 2. collect whatever is ready
            by_conn = {w.conn: w for w in self.workers.values()}
            for conn in wait(list(by_conn), timeout=0.05):
                w = by_conn[conn]
                try:
                    kind, idx, attempt, payload = conn.recv()
                except (EOFError, OSError):
                    continue  # dead worker; handled by the health check below
                w.inflight = None
                if kind == "ok":
                    if results[idx] is None:
                        results[idx] = payload
                        remaining -= 1
                        if idx in failed_at:
                            self.stats.recovery_s.append(time.monotonic() - failed_at.pop(idx))
                    else:
                        self.stats.duplicates_ignored += 1
                else:
                    self.stats.errors += 1
                    log.warning("task %d attempt %d errored on worker %d:\n%s", idx, attempt, w.wid, payload)
                    requeue(idx, payload.strip().splitlines()[-1])

            # 3. health checks: crashed or hung workers, dead spares
            self._check_spares()
            now = time.monotonic()
            for w in list(self.workers.values()):
                if not w.proc.is_alive():
                    self.stats.crashes += 1
                    lost = w.inflight
                    self._respawn(w, f"exit code {w.proc.exitcode}")
                    if lost:
                        requeue(lost[0], "worker crashed")
                elif w.inflight and now - w.inflight[2] > self.rc.task_timeout_s:
                    self.stats.timeouts += 1
                    lost = w.inflight
                    self._respawn(w, f"task {lost[0]} exceeded {self.rc.task_timeout_s}s")
                    requeue(lost[0], "timeout")
        return results  # type: ignore[return-value]
