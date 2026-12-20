import time
from threading import Event, current_thread, main_thread

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog

from app.desktop import MainWindow
from app.models import Parameter


class Target:
    name = "Normal target"
    parameters = (Parameter("x", 0.0),)

    def log_density(self, theta):
        return -0.5 * np.sum(theta**2)


def test_run_completes_and_reset_unlocks_settings(qtbot):
    window = MainWindow(Target())
    qtbot.addWidget(window)
    window.show()
    window.samples.setValue(20)
    window.warmup.setValue(5)
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.run_state.text() == "Complete", timeout=10000)
    assert "20 / 20" in window.count_label.text()
    assert not window.configuration.isEnabled()
    qtbot.mouseClick(window.reset_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.configuration.isEnabled(), timeout=10000)
    assert window.count_label.text().startswith("0 / 0")


def test_invalid_initial_value_is_recoverable(qtbot):
    window = MainWindow(Target())
    qtbot.addWidget(window)
    window.show()
    window.initial_inputs[0].setText("1e999")
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    assert "Cannot start" in window.statusBar().currentMessage()
    window.initial_inputs[0].setText("1e-20")
    window.samples.setValue(2)
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.run_state.text() == "Complete", timeout=10000)


def test_replay_summary_excludes_warmup(qtbot):
    window = MainWindow(Target())
    qtbot.addWidget(window)
    window.show()
    window.samples.setValue(20)
    window.warmup.setValue(5)
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.run_state.text() == "Complete", timeout=10000)
    window.tabs.setCurrentIndex(2)
    window.position.setValue(5)
    assert window.summary.item(0, 1).text() == "—"
    window.position.setValue(20)
    assert window.summary.item(0, 1).text() != "—"


def test_export_contains_completed_samples_even_after_replay(
    qtbot, tmp_path, monkeypatch
):
    window = MainWindow(Target())
    qtbot.addWidget(window)
    window.show()
    window.samples.setValue(10)
    window.warmup.setValue(3)
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.run_state.text() == "Complete", timeout=10000)
    window.position.setValue(4)
    path = tmp_path / "samples.csv"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *args: (str(path), "CSV")
    )
    qtbot.mouseClick(window.export_button, Qt.MouseButton.LeftButton)
    rows = path.read_text().splitlines()
    assert rows[0] == "sample,warmup,x"
    assert len(rows) == 11
    assert rows[1].startswith("1,1,")
    assert rows[4].startswith("4,0,")


def test_step_from_ready_records_one_sample(qtbot):
    window = MainWindow(Target())
    qtbot.addWidget(window)
    window.show()
    qtbot.mouseClick(window.step_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.run_state.text() == "Paused", timeout=10000)
    assert window.count_label.text().startswith("1 / 1")


def test_worker_error_is_visible_and_reset_recovers(qtbot):
    class Broken(Target):
        def log_density(self, theta):
            if theta[0] != 0:
                raise ValueError("model failed")
            return 0.0

    window = MainWindow(Broken())
    qtbot.addWidget(window)
    window.show()
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.run_state.text() == "Error", timeout=10000)
    assert "model failed" in window.statusBar().currentMessage()
    qtbot.mouseClick(window.reset_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.configuration.isEnabled(), timeout=10000)


def test_close_waits_for_slow_callback(qtbot):
    entered = Event()
    release = Event()

    class Slow(Target):
        def log_density(self, theta):
            if theta[0] != 0:
                entered.set()
                release.wait(5)
            return 0.0

    window = MainWindow(Slow())
    qtbot.addWidget(window)
    window.show()
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(entered.is_set, timeout=10000)
    window.close()
    assert window.isVisible()
    assert "Waiting" in window.statusBar().currentMessage()
    release.set()
    qtbot.waitUntil(lambda: not window.isVisible(), timeout=10000)


def test_initial_density_does_not_block_reset(qtbot):
    entered = Event()
    release = Event()

    class SlowInitial(Target):
        def log_density(self, theta):
            assert current_thread() is not main_thread()
            entered.set()
            release.wait(5)
            return 0.0

    window = MainWindow(SlowInitial())
    qtbot.addWidget(window)
    window.show()
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(entered.is_set, timeout=1000)
    qtbot.mouseClick(window.reset_button, Qt.MouseButton.LeftButton)
    assert "Waiting" in window.statusBar().currentMessage()
    release.set()
    qtbot.waitUntil(lambda: window.configuration.isEnabled(), timeout=10000)


def test_prediction_waits_without_blocking_close(qtbot):
    entered = Event()
    release = Event()

    class SlowPrediction(Target):
        data = np.array([[0.0, 0.0], [1.0, 1.0]])

        def predict(self, x, theta):
            assert current_thread() is not main_thread()
            entered.set()
            release.wait(5)
            return x * theta[0]

    window = MainWindow(SlowPrediction())
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(entered.is_set, timeout=1000)
    window.close()
    assert window.isVisible()
    assert "Waiting" in window.statusBar().currentMessage()
    release.set()
    qtbot.waitUntil(lambda: not window.isVisible(), timeout=10000)


def test_prediction_error_does_not_hide_samples(qtbot):
    class BrokenPrediction(Target):
        data = np.array([[0.0, 0.0], [1.0, 1.0]])

        def predict(self, x, theta):
            if theta[0] != 0:
                raise ValueError("prediction failed")
            return x * theta[0]

    window = MainWindow(BrokenPrediction())
    qtbot.addWidget(window)
    window.show()
    window.samples.setValue(2)
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.run_state.text() == "Complete", timeout=10000)
    qtbot.waitUntil(
        lambda: "prediction failed" in window.statusBar().currentMessage(),
        timeout=10000,
    )
    assert "2 / 2" in window.count_label.text()
    assert len(window.trace_curves[0].getData()[0]) == 2
    qtbot.mouseClick(window.reset_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.configuration.isEnabled(), timeout=10000)
    assert "prediction failed" not in window.statusBar().currentMessage()


def test_pause_step_and_resume(qtbot):
    entered = Event()
    release = Event()

    class Slow(Target):
        def log_density(self, theta):
            if theta[0] != 0:
                entered.set()
                release.wait(5)
            return 0.0

    window = MainWindow(Slow())
    qtbot.addWidget(window)
    window.show()
    window.samples.setValue(70)
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(entered.is_set, timeout=10000)
    qtbot.mouseClick(window.pause_button, Qt.MouseButton.LeftButton)
    release.set()
    qtbot.waitUntil(lambda: window.run_state.text() == "Paused", timeout=10000)
    assert "64 / 64" in window.count_label.text()
    qtbot.mouseClick(window.step_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: "65 / 65" in window.count_label.text(), timeout=10000)
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.run_state.text() == "Complete", timeout=10000)
    assert "70 / 70" in window.count_label.text()


def test_four_parameter_regression_views(qtbot):
    class Quadratic:
        name = "Quadratic regression"
        parameters = tuple(Parameter(name, 0.0) for name in ("a", "b", "c", "d"))
        data = np.array([[0.0, 0.0], [1.0, 1.0]])

        def log_density(self, theta):
            return -np.sum(theta**2)

        def predict(self, x, theta):
            return theta[0] + theta[1] * x + theta[2] * x**2 + theta[3] * x**3

    window = MainWindow(Quadratic())
    qtbot.addWidget(window)
    window.show()
    window.samples.setValue(2)
    window.warmup.setValue(0)
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.run_state.text() == "Complete", timeout=10000)
    qtbot.waitUntil(lambda: window.fit_curve.getData()[0] is not None, timeout=10000)
    assert len(window.trace_curves) == 4
    window.tabs.setCurrentIndex(2)
    assert [window.summary.item(i, 0).text() for i in range(4)] == ["a", "b", "c", "d"]


def test_initial_density_error_is_visible(qtbot):
    class BrokenInitial(Target):
        def log_density(self, theta):
            raise ValueError("initial density failed")

    window = MainWindow(BrokenInitial())
    qtbot.addWidget(window)
    window.show()
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.run_state.text() == "Error", timeout=10000)
    assert "initial density failed" in window.statusBar().currentMessage()
    qtbot.mouseClick(window.reset_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.configuration.isEnabled(), timeout=10000)


@pytest.mark.parametrize("data", [[], [[1]], [[1, float("nan")]]])
def test_invalid_custom_fit_data_is_rejected(qtbot, data):
    class InvalidData(Target):
        def predict(self, x, theta):
            return x

    model = InvalidData()
    model.data = data
    with pytest.raises(ValueError, match="finite x and y"):
        MainWindow(model)


@pytest.mark.parametrize(
    "result", [lambda x: x[:-1], lambda x: np.full_like(x, np.nan)]
)
def test_invalid_custom_predictions_are_reported(qtbot, result):
    class InvalidPrediction(Target):
        data = np.array([[0.0, 0.0], [1.0, 1.0]])

        def predict(self, x, theta):
            return result(x)

    window = MainWindow(InvalidPrediction())
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(
        lambda: "Predictions must be finite" in window.statusBar().currentMessage(),
        timeout=10000,
    )
    window.close()


def test_slow_predictions_update_while_sampling(qtbot):
    class SlowFit(Target):
        data = np.array([[0.0, 0.0], [1.0, 1.0]])

        def log_density(self, theta):
            time.sleep(0.001)
            return -(theta[0] ** 2)

        def predict(self, x, theta):
            time.sleep(0.2)
            return x + theta[0]

    window = MainWindow(SlowFit())
    qtbot.addWidget(window)
    window.show()
    window.samples.setValue(5000)
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.position.maximum() >= 128, timeout=10000)
    qtbot.waitUntil(lambda: window.fit_curve.getData()[0] is not None, timeout=10000)
    assert window.run_state.text() == "Running"
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible(), timeout=10000)
