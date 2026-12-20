"""Headless sampling execution and completed history."""

from dataclasses import dataclass
from threading import Condition, Thread

import numpy as np

from app.sampling import SampleBatch, Sampler


@dataclass(frozen=True)
class RunnerStatus:
    state: str
    completed: int
    error: str | None


@dataclass(frozen=True)
class History:
    draws: np.ndarray
    statistics: dict[str, np.ndarray]
    warmup: np.ndarray

    @property
    def posterior(self):
        return self.draws[~self.warmup]


class SamplingRunner:
    """One experiment. Poll for status; request history only when needed."""

    def __init__(
        self,
        sampler: Sampler,
        parameters: int,
        samples: int,
        warmup: int,
        batch_size: int = 64,
    ):
        if any(
            isinstance(x, bool) or not isinstance(x, int)
            for x in (parameters, samples, warmup, batch_size)
        ):
            raise ValueError("Counts must be integers.")
        if (
            parameters < 1
            or samples < 1
            or not 0 <= warmup <= samples
            or batch_size < 1
        ):
            raise ValueError("Invalid parameter, sample, warmup or batch count.")
        self.sampler = sampler
        self.parameters = parameters
        self.samples = samples
        self.warmup = warmup
        self.batch_size = batch_size
        self._condition = Condition()
        self._batches = []
        self._count = 0
        self._state = "ready"
        self._error = None
        self._steps = 0
        self._inflight = 0
        self._thread = None

    def run(self):
        with self._condition:
            if self._state not in ("ready", "paused", "pausing"):
                raise RuntimeError("Runner cannot run in its current state.")
            self._state = "running"
            self._steps = 0
            if self._thread is None:
                self._thread = Thread(target=self._work, daemon=False)
                self._thread.start()
            self._condition.notify_all()

    def pause(self):
        with self._condition:
            if self._state == "running":
                self._state = "pausing"
                self._condition.notify_all()

    def step(self):
        with self._condition:
            if self._state == "ready":
                self._state = "paused"
                self._thread = Thread(target=self._work, daemon=False)
                self._thread.start()
            if self._state != "paused":
                raise RuntimeError("Step requires a settled pause.")
            if self._count + self._steps + self._inflight >= self.samples:
                raise RuntimeError("Sample limit reached.")
            self._steps += 1
            self._condition.notify_all()

    def stop(self, timeout=0):
        with self._condition:
            if self._state not in ("done", "error", "stopped"):
                self._state = "stopping"
                self._condition.notify_all()
            thread = self._thread
            if thread is None:
                self._state = "stopped"
        if thread is not None and timeout:
            thread.join(timeout)
        with self._condition:
            return self._state != "stopping"

    def reset(self, timeout=0):
        """Stop and clear history when safe; return False while a callback runs."""
        if not self.stop(timeout):
            return False
        with self._condition:
            self._batches.clear()
            self._count = 0
            self._error = None
            self._steps = 0
            self._state = "stopped"
        return True

    def poll(self):
        with self._condition:
            state = self._state
            if state == "paused" and (self._steps or self._inflight):
                state = "stepping"
            return RunnerStatus(state, self._count, self._error)

    def history(self, prefix=None):
        with self._condition:
            if prefix is None:
                prefix = self._count
            if (
                isinstance(prefix, bool)
                or not isinstance(prefix, int)
                or not 0 <= prefix <= self._count
            ):
                raise ValueError("Prefix must select completed draws.")
            batches = tuple(self._batches)
        names = set().union(*(batch.statistics for batch in batches))
        selected = []
        remaining = prefix
        for batch in batches:
            if not remaining:
                break
            count = min(remaining, len(batch.draws))
            selected.append((batch, count))
            remaining -= count
        if selected:
            draws = np.concatenate([batch.draws[:count] for batch, count in selected])
        else:
            draws = np.empty((0, self.parameters))
        statistics = {}
        for name in names:
            parts = [
                np.ma.array(batch.statistics[name][:count])
                if name in batch.statistics
                else np.ma.masked_all(count)
                for batch, count in selected
            ]
            statistics[name] = np.ma.concatenate(parts) if parts else np.ma.array([])
        return History(draws, statistics, np.arange(prefix) < self.warmup)

    def _work(self):
        while True:
            with self._condition:
                if self._state == "stopping":
                    self._state = "stopped"
                    return
                if self._count == self.samples:
                    self._state = "done"
                    return
                if self._state == "pausing":
                    self._state = "paused"
                while self._state == "paused" and not self._steps:
                    self._condition.wait()
                if self._state == "stopping":
                    continue
                if self._state == "paused":
                    count = 1
                    self._steps -= 1
                else:
                    count = min(self.batch_size, self.samples - self._count)
                self._inflight = count
            try:
                batch = self.sampler.advance(count)
                if not isinstance(batch, SampleBatch):
                    raise ValueError("Sampler must return a SampleBatch.")
                batch = SampleBatch(batch.draws, batch.statistics)
                if batch.draws.shape != (count, self.parameters):
                    raise ValueError("Sampler returned an incorrect draw shape.")
                with self._condition:
                    self._inflight = 0
                    self._batches.append(batch)
                    self._count += count
            except Exception as exc:
                with self._condition:
                    self._inflight = 0
                    self._error = f"{type(exc).__name__}: {exc}"
                    self._state = "error"
                return
