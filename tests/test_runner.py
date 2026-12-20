import time
from threading import Event

import numpy as np

from app.mcmc import MetropolisHastings
from app.models import Parameter
from app.runner import SamplingRunner
from app.sampling import SampleBatch


class CountingSampler:
    def __init__(self):
        self.value = 0

    def advance(self, count):
        values = np.arange(self.value + 1, self.value + count + 1)
        self.value += count
        return SampleBatch(values[:, None])


def wait_for(runner, state):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if runner.poll().state == state:
            return
        time.sleep(0.001)
    raise AssertionError(runner.poll())


def test_run_and_replay_completed_history():
    runner = SamplingRunner(CountingSampler(), 1, samples=5, warmup=2, batch_size=2)
    runner.run()
    wait_for(runner, "done")
    history = runner.history(3)
    np.testing.assert_array_equal(history.draws[:, 0], [1, 2, 3])
    np.testing.assert_array_equal(history.warmup, [True, True, False])
    np.testing.assert_array_equal(history.posterior[:, 0], [3])
    assert len(runner.history().draws) == 5


def test_pause_steps_resume_and_limit():
    entered, release = Event(), Event()

    class SlowSampler(CountingSampler):
        def advance(self, count):
            entered.set()
            assert release.wait(3)
            return super().advance(count)

    runner = SamplingRunner(SlowSampler(), 1, samples=6, warmup=2, batch_size=2)
    runner.run()
    assert entered.wait(3)
    runner.pause()
    release.set()
    wait_for(runner, "paused")
    assert runner.poll().completed == 2
    runner.step()
    runner.step()
    deadline = time.monotonic() + 3
    while runner.poll().completed != 4 and time.monotonic() < deadline:
        time.sleep(0.001)
    assert runner.poll().completed == 4
    runner.run()
    wait_for(runner, "done")
    np.testing.assert_array_equal(runner.history().draws[:, 0], [1, 2, 3, 4, 5, 6])


def test_stop_reset_wait_for_callback_and_keep_completed_result():
    entered, release = Event(), Event()

    class SlowSampler(CountingSampler):
        def advance(self, count):
            entered.set()
            assert release.wait(3)
            return super().advance(count)

    runner = SamplingRunner(SlowSampler(), 1, samples=20, warmup=0, batch_size=2)
    runner.run()
    assert entered.wait(3)
    assert not runner.reset()
    assert runner.poll().state == "stopping"
    release.set()
    wait_for(runner, "stopped")
    assert len(runner.history().draws) == 2
    assert runner.reset()
    assert len(runner.history().draws) == 0


def test_invalid_batch_and_callback_error_are_visible():
    class BrokenSampler:
        def advance(self, count):
            return SampleBatch(np.ones((count, 2)))

    runner = SamplingRunner(BrokenSampler(), 1, samples=3, warmup=0)
    runner.run()
    wait_for(runner, "error")
    assert "shape" in runner.poll().error
    assert len(runner.history().draws) == 0


def test_stop_does_not_require_polling_between_batches():
    runner = SamplingRunner(
        CountingSampler(), 1, samples=100000, warmup=0, batch_size=1
    )
    runner.run()
    deadline = time.monotonic() + 3
    while runner.poll().completed < 3 and time.monotonic() < deadline:
        time.sleep(0.001)
    assert runner.stop(timeout=3)
    assert runner.poll().state == "stopped"


def test_seeded_sampler_is_stable_across_batch_sizes():
    class Normal:
        name = "normal"
        parameters = (Parameter("x", 0),)

        def log_density(self, x):
            return -0.5 * x[0] ** 2

    model = Normal()
    first = SamplingRunner(MetropolisHastings(model, [0], seed=19), 1, 37, 5, 1)
    second = SamplingRunner(MetropolisHastings(model, [0], seed=19), 1, 37, 5, 8)
    first.run()
    second.run()
    wait_for(first, "done")
    wait_for(second, "done")
    np.testing.assert_array_equal(first.history().draws, second.history().draws)


def test_optional_statistics_and_replay_remain_aligned():
    class PartialStats(CountingSampler):
        def advance(self, count):
            batch = super().advance(count)
            stats = {"accepted": np.ones(count)} if self.value <= 2 else {}
            return SampleBatch(batch.draws, stats)

    runner = SamplingRunner(PartialStats(), 1, 4, 1, 2)
    runner.run()
    wait_for(runner, "done")
    history = runner.history()
    np.testing.assert_array_equal(
        history.statistics["accepted"].mask, [False, False, True, True]
    )
    np.testing.assert_array_equal(runner.history(1).statistics["accepted"], [1])


def test_step_starts_ready_runner_and_advances_once():
    runner = SamplingRunner(CountingSampler(), 1, samples=3, warmup=0)
    runner.step()
    wait_for(runner, "paused")
    assert runner.poll().completed == 1
    np.testing.assert_array_equal(runner.history().draws[:, 0], [1])
    runner.run()
    wait_for(runner, "done")


def test_short_replay_does_not_retain_full_history_allocation():
    runner = SamplingRunner(
        CountingSampler(), 1, samples=1000, warmup=0, batch_size=500
    )
    runner.run()
    wait_for(runner, "done")
    draws = runner.history(1).draws
    assert draws.nbytes == 8
    assert draws.base is None or draws.base.nbytes <= draws.nbytes


def test_seeded_sampler_matches_after_pause_step_and_resume():
    class Normal:
        name = "normal"
        parameters = (Parameter("x", 0),)

        def log_density(self, x):
            return -0.5 * x[0] ** 2

    entered, release = Event(), Event()
    model = Normal()
    reference = SamplingRunner(MetropolisHastings(model, [0], seed=19), 1, 37, 5, 8)

    class GatedSampler:
        def __init__(self):
            self.sampler = MetropolisHastings(model, [0], seed=19)

        def advance(self, count):
            entered.set()
            assert release.wait(3)
            return self.sampler.advance(count)

    runner = SamplingRunner(GatedSampler(), 1, 37, 5, 8)
    reference.run()
    runner.run()
    assert entered.wait(3)
    runner.pause()
    release.set()
    wait_for(runner, "paused")
    runner.step()
    runner.step()
    wait_for(runner, "paused")
    assert runner.poll().completed == 10
    runner.run()
    wait_for(runner, "done")
    wait_for(reference, "done")
    np.testing.assert_array_equal(runner.history().draws, reference.history().draws)
