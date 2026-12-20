from threading import Event

import numpy as np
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
