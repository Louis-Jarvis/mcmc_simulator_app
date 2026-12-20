"""A small Qt interface over model definitions and the sampler protocol."""

import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QLocale, Qt, QTimer
from PySide6.QtGui import QColor, QDoubleValidator, QFont
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.mcmc import MetropolisHastings
from app.models import (
    Model,
    linear_regression,
    load_model,
    validate_model,
)
from app.runner import SamplingRunner
from app.sampling import Sampler
from app.theme import ACCENT, BORDER, MUTED, SURFACE, TEXT, apply_theme

ROOT = Path(__file__).resolve().parent.parent


def validated_prediction(predict, x, theta):
    values = np.asarray(predict(x, theta), dtype=float)
    if values.shape != x.shape or not np.isfinite(values).all():
        raise ValueError("Predictions must be finite and match x shape.")
    return values


class MetropolisHastingsSettings(QWidget):
    def __init__(self):
        super().__init__()
        layout = QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        layout.setVerticalSpacing(7)
        self.scale = QDoubleSpinBox()
        self.scale.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.scale.setRange(0.001, 10)
        self.scale.setDecimals(3)
        self.scale.setSingleStep(0.05)
        self.scale.setValue(0.1)
        self.scale.setToolTip(
            "Multiplier for model proposal scales. Positive parameters use the "
            "original gamma proposal; see README for its scale convention."
        )
        layout.addRow("Proposal scale", self.scale)

    def make_sampler(self, model: Model, initial, seed: int) -> Sampler:
        scale = self.scale.value()
        return DeferredSampler(lambda: MetropolisHastings(model, initial, seed, scale))


class DeferredSampler:
    def __init__(self, factory):
        self.factory = factory
        self.sampler = None

    def advance(self, count):
        if self.sampler is None:
            self.sampler = self.factory()
        return self.sampler.advance(count)


# Add a sampler and its settings widget here. Neither plots nor the runner change.
SAMPLER_SETTINGS = {"Metropolis–Hastings": MetropolisHastingsSettings}


class MainWindow(QMainWindow):
    def __init__(self, model: Model):
        super().__init__()
        validate_model(model)
        self.model = model
        self.fit_data = None
        if callable(getattr(model, "predict", None)) and hasattr(model, "data"):
            try:
                data = np.asarray(model.data, dtype=float)
                if (
                    data.ndim != 2
                    or data.shape[1] != 2
                    or not len(data)
                    or not np.isfinite(data).all()
                ):
                    raise ValueError
                self.fit_data = data.copy()
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Model data must contain finite x and y columns."
                ) from exc
        self.worker: SamplingRunner | None = None
        self.history = None
        self.pending = None
        self.last_state = "ready"
        self.last_render = 0.0
        self.running = False
        self.error = ""
        self.prediction_error = ""
        self.prediction_executor = ThreadPoolExecutor(max_workers=1)
        self.prediction = None
        self.prediction_request = None
        self.prediction_version = 0
        self.prediction_generation = 0
        self.setWindowTitle("MCMC")
        self.resize(1220, 900)
        self.setMinimumSize(980, 740)
        apply_theme(self)
        self.ink = QColor(TEXT)
        self.background = QColor(SURFACE)
        self.accent = QColor(ACCENT)
        self.muted = QColor(MUTED)
        self.observation_colour = QColor(MUTED)
        self.observation_colour.setAlpha(100)
        pg.setConfigOptions(antialias=False)
        self._build_ui()
        self.timer = QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self.drain_batches)
        self.timer.start()
        self._update_controls()
        self.render()
        for entry in self.initial_inputs:
            entry.editingFinished.connect(self.render)

    def _build_ui(self):
        container = QWidget()
        self.setCentralWidget(container)
        outer = QVBoxLayout(container)
        outer.setContentsMargins(24, 20, 24, 10)
        outer.setSpacing(16)
        header = QHBoxLayout()
        title = QLabel("MCMC")
        title.setObjectName("appTitle")
        header.addWidget(title)
        model_name = QLabel(self.model.name)
        model_name.setObjectName("modelName")
        header.addSpacing(12)
        header.addWidget(model_name)
        header.addStretch()
        self.run_state = QLabel("Ready")
        self.run_state.setObjectName("runState")
        header.addWidget(self.run_state)
        outer.addLayout(header)
        splitter = QSplitter()
        outer.addWidget(splitter, 1)
        self.configuration = QWidget()
        self.configuration.setObjectName("settings")
        self.configuration.setMinimumWidth(240)
        self.configuration.setMaximumWidth(270)
        controls = QVBoxLayout(self.configuration)
        controls.setContentsMargins(18, 18, 18, 16)
        controls.setSpacing(18)
        settings_title = QLabel("Settings")
        settings_title.setObjectName("sectionTitle")
        controls.addWidget(settings_title)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setVerticalSpacing(7)
        self.algorithm = QComboBox()
        self.algorithm.addItems(SAMPLER_SETTINGS)
        self.algorithm.currentTextChanged.connect(self._change_sampler)
        form.addRow("Algorithm", self.algorithm)
        self.samples = QSpinBox()
        self.samples.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.samples.setRange(2, 100_000)
        self.samples.setValue(10_000)
        self.samples.valueChanged.connect(
            lambda value: self.warmup.setMaximum(value - 1)
        )
        form.addRow("Samples", self.samples)
        self.warmup = QSpinBox()
        self.warmup.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.warmup.setRange(0, self.samples.value() - 1)
        self.warmup.setValue(1_000)
        form.addRow("Warmup", self.warmup)
        self.seed = QSpinBox()
        self.seed.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.seed.setRange(0, 2**31 - 1)
        self.seed.setValue(42)
        form.addRow("Seed", self.seed)
        controls.addLayout(form)
        self.settings_layout = QVBoxLayout()
        self.settings_layout.setContentsMargins(0, 0, 0, 0)
        controls.addLayout(self.settings_layout)
        self.settings = None
        self._change_sampler(self.algorithm.currentText())
        starts = QGroupBox("Initial values")
        starts_form = QFormLayout(starts)
        starts_form.setContentsMargins(0, 6, 0, 0)
        starts_form.setVerticalSpacing(10)
        self.initial_inputs = []
        for parameter in self.model.parameters:
            entry = QLineEdit(repr(float(parameter.initial)))
            validator = QDoubleValidator(entry)
            validator.setLocale(QLocale.c())
            entry.setValidator(validator)
            entry.setAccessibleName(f"Initial {parameter.name}")
            starts_form.addRow(parameter.name, entry)
            self.initial_inputs.append(entry)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(starts)
        controls.addWidget(scroll, 1)
        self.export_button = QPushButton("Save samples…")
        self.export_button.setObjectName("saveButton")
        self.export_button.clicked.connect(self.export_samples)
        splitter.addWidget(self.configuration)
        display = QWidget()
        plots_layout = QVBoxLayout(display)
        plots_layout.setContentsMargins(6, 0, 0, 0)
        plots_layout.setSpacing(18)
        self.fit_curve = None
        if self.fit_data is not None:
            self.fit_plot = self._plot("Fit", "x", "y")
            self.fit_plot.setMinimumHeight(200)
            self.fit_plot.addLegend(
                offset=(16, 12), labelTextColor=MUTED, labelTextSize="11px"
            )
            self.fit_plot.plot(
                self.fit_data[:, 0],
                self.fit_data[:, 1],
                pen=None,
                symbol="o",
                symbolSize=4,
                symbolPen=None,
                symbolBrush=self.observation_colour,
                name="Data",
            )
            self.fit_x = np.linspace(
                self.fit_data[:, 0].min(), self.fit_data[:, 0].max(), 200
            )
            self.fit_curve = self.fit_plot.plot(
                pen=pg.mkPen(self.accent, width=2), name="Current sample"
            )
            self.fit_plot.enableAutoRange(axis="x", enable=False)
            self.fit_plot.setXRange(self.fit_x.min(), self.fit_x.max(), padding=0.03)
            plots_layout.addWidget(self.fit_plot, 2)
        self.tabs = QTabWidget()
        plots_layout.addWidget(self.tabs, 3)
        self.trace_plots = []
        self.trace_curves = []
        self.markers = []
        self.hist_curves = []
        trace_page = QWidget()
        trace_page.setObjectName("tracePage")
        trace_layout = QVBoxLayout(trace_page)
        trace_layout.setContentsMargins(16, 14, 16, 14)
        trace_layout.setSpacing(14)
        hist_page = QWidget()
        hist_page.setObjectName("histPage")
        hist_layout = QVBoxLayout(hist_page)
        hist_layout.setContentsMargins(16, 14, 16, 14)
        hist_layout.setSpacing(14)
        for parameter in self.model.parameters:
            plot = self._plot("", "Sample", parameter.name)
            plot.setMinimumHeight(110)
            curve = plot.plot(pen=pg.mkPen(self.accent, width=1))
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)
            marker = pg.LinearRegionItem(
                (0, self.warmup.value()),
                movable=False,
                brush=pg.mkBrush(115, 150, 165, 25),
                pen=pg.mkPen(None),
            )
            marker.setZValue(-10)
            plot.addItem(marker)
            trace_layout.addWidget(plot)
            self.trace_plots.append(plot)
            self.trace_curves.append(curve)
            self.markers.append(marker)
            histogram = self._plot("", parameter.name, "Count")
            histogram.setMinimumHeight(160)
            bars = histogram.plot(
                stepMode="center",
                fillLevel=0,
                brush=pg.mkBrush(self.accent),
                pen=pg.mkPen(None),
            )
            hist_layout.addWidget(histogram)
            self.hist_curves.append(bars)
        for name, page in (("Traces", trace_page), ("Distributions", hist_page)):
            scroller = QScrollArea()
            scroller.setWidgetResizable(True)
            scroller.setWidget(page)
            self.tabs.addTab(scroller, name)
        self.summary = QTableWidget(len(self.model.parameters), 5)
        self.summary.setHorizontalHeaderLabels(
            ["Parameter", "Mean", "Std. dev.", "2.5%", "97.5%"]
        )
        self.summary.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.summary.verticalHeader().hide()
        self.summary.verticalHeader().setDefaultSectionSize(46)
        self.summary.setShowGrid(False)
        self.summary.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tabs.addTab(self.summary, "Summary")
        splitter.addWidget(display)
        splitter.setStretchFactor(1, 1)
        buttons = QHBoxLayout()
        self.run_button = QPushButton("Run")
        self.run_button.setObjectName("runButton")
        self.run_button.clicked.connect(self.run_samples)
        self.pause_button = QPushButton("Pause")
        self.pause_button.clicked.connect(self.pause_samples)
        self.step_button = QPushButton("Step")
        self.step_button.clicked.connect(self.step_sample)
        self.reset_button = QPushButton("Reset")
        self.reset_button.setObjectName("resetButton")
        self.reset_button.clicked.connect(self.reset_samples)
        for button in (
            self.run_button,
            self.pause_button,
            self.step_button,
            self.reset_button,
        ):
            buttons.addWidget(button)
        buttons.addWidget(self.export_button)
        buttons.addStretch()
        self.count_label = QLabel("0 samples")
        self.count_label.setObjectName("sampleCount")
        buttons.addWidget(self.count_label)
        outer.addLayout(buttons)
        self.position = QSlider(Qt.Orientation.Horizontal)
        self.position.setAccessibleName("Displayed sample")
        self.position.setRange(0, 0)
        self.position.valueChanged.connect(self.render)
        self.tabs.currentChanged.connect(self.render)
        outer.addWidget(self.position)
        self.statusBar().showMessage("Ready. Warmup is excluded from summaries.")

    def _plot(self, title, bottom, left):
        plot = pg.PlotWidget(background=self.background)
        if title:
            plot.setTitle(title, color=self.ink.name(), size="11pt")
        for location, label in (("bottom", bottom), ("left", left)):
            axis = plot.getAxis(location)
            axis.enableAutoSIPrefix(False)
            axis.setTextPen(pg.mkPen(self.muted))
            axis.setPen(pg.mkPen(BORDER))
            axis.setStyle(tickLength=0, tickTextOffset=8, maxTickLevel=0)
            axis.setTickFont(QFont(self.font().family(), 9))
            if location == "left":
                axis.setTickDensity(0.25)
            axis.setLabel(label, color=MUTED)
        plot.showGrid(x=False, y=True, alpha=0.1)
        plot.getPlotItem().layout.setContentsMargins(12, 10, 12, 8)
        plot.setMenuEnabled(False)
        return plot

    def _change_sampler(self, name):
        if self.settings is not None:
            self.settings_layout.removeWidget(self.settings)
            self.settings.deleteLater()
        self.settings = SAMPLER_SETTINGS[name]()
        self.settings.setObjectName("samplerSettings")
        self.settings_layout.addWidget(self.settings)

    def _ensure_worker(self):
        if self.worker is not None:
            return True
        try:
            sampler = self.settings.make_sampler(
                self.model, self._initial_values(), self.seed.value()
            )
            self.worker = SamplingRunner(
                sampler,
                len(self.model.parameters),
                self.samples.value(),
                self.warmup.value(),
            )
            self.configuration.setEnabled(False)
            for marker in self.markers:
                marker.setRegion((0, self.warmup.value()))
            return True
        except Exception as exc:
            self.statusBar().showMessage(f"Cannot start: {exc}")
            return False

    def run_samples(self):
        if self._ensure_worker():
            self.worker.run()
            self.drain_batches()

    def pause_samples(self):
        if self.worker:
            self.worker.pause()
            self.drain_batches()

    def step_sample(self):
        if self._ensure_worker():
            self.worker.step()
            self.drain_batches()

    def reset_samples(self):
        self.prediction_version += 1
        self.prediction_generation += 1
        self.prediction_request = None
        if (self.worker and not self.worker.stop()) or self.prediction is not None:
            self.pending = "reset"
            self.statusBar().showMessage("Waiting for the current model evaluation…")
            self._update_controls()
            return
        self._finish_reset()

    def _finish_reset(self):
        self.worker = None
        self.history = None
        self.pending = None
        self.prediction_error = ""
        self.configuration.setEnabled(True)
        self.position.setRange(0, 0)
        self.last_state = "ready"
        self._update_controls()
        self.render()
        self.statusBar().showMessage("Ready. Warmup is excluded from summaries.")

    def drain_batches(self):
        self._poll_prediction()
        if self.pending:
            stopped = self.worker is None or self.worker.poll().state in (
                "stopped",
                "done",
                "error",
            )
            if stopped and self.prediction is None:
                action = self.pending
                if action == "close":
                    self.pending = None
                    self.close()
                else:
                    self._finish_reset()
            return
        if self.worker is None:
            return
        status = self.worker.poll()
        old_count = self.position.maximum()
        if status.completed != old_count:
            follow = self.position.value() == old_count
            self.history = self.worker.history()
            self.position.blockSignals(True)
            self.position.setRange(0, status.completed)
            if follow:
                self.position.setValue(status.completed)
            self.position.blockSignals(False)
            now = time.monotonic()
            if (
                self.tabs.currentIndex() == 0
                or now - self.last_render >= 0.5
                or status.state in ("done", "paused", "error")
            ):
                self.render()
                self.last_render = now
        if (
            status.state in ("done", "paused", "error")
            and status.state != self.last_state
            and status.completed == old_count
        ):
            self.render()
        if status.error:
            self.statusBar().showMessage(f"Stopped: {status.error}")
        elif self.prediction_error:
            self.statusBar().showMessage(self.prediction_error)
        elif status.state != self.last_state:
            self.statusBar().showMessage(status.state.capitalize() + ".")
        self.last_state = status.state
        self._update_controls()

    def _update_controls(self):
        status = self.worker.poll() if self.worker else None
        state = self.last_state if status else "ready"
        labels = {"done": "Complete", "pausing": "Pausing", "stepping": "Stepping"}
        self.run_state.setText(labels.get(state, state.capitalize()))
        active = self.pending is None
        self.run_button.setEnabled(active and state in ("ready", "paused"))
        self.pause_button.setEnabled(active and state == "running")
        self.step_button.setEnabled(active and state in ("ready", "paused"))
        self.reset_button.setEnabled(active and self.worker is not None)
        self.position.setEnabled(
            active
            and state not in ("running", "pausing", "stepping")
            and bool(status and status.completed)
        )
        self.export_button.setEnabled(bool(status and status.completed))

    def _initial_values(self):
        values = np.array([float(entry.text()) for entry in self.initial_inputs])
        if not np.isfinite(values).all():
            raise ValueError("Initial values must be finite.")
        for parameter, value in zip(self.model.parameters, values, strict=True):
            if parameter.positive and value <= 0:
                raise ValueError(f"{parameter.name} must be above zero.")
        return values

    def render(self):
        try:
            self._render_plots()
        except Exception as exc:
            self.statusBar().showMessage(f"Check initial values: {exc}")

    def _render_plots(self):
        count = self.position.value() if self.history is not None else 0
        theta = self.history.draws[count - 1] if count else self._initial_values()
        if self.fit_curve is not None and not self.pending:
            self.prediction_version += 1
            self.prediction_request = (
                self.prediction_version,
                self.prediction_generation,
                theta.copy(),
            )
            self._start_prediction()
        draws = (
            self.history.draws[:count]
            if self.history is not None
            else np.empty((0, len(self.model.parameters)))
        )
        posterior = draws[self.warmup.value() :]
        if self.tabs.currentIndex() == 0:
            # Bound plotted points while retaining extrema in each interval.
            if count > 2000:
                edges = np.linspace(0, count, 1001, dtype=int)
                for i, curve in enumerate(self.trace_curves):
                    indices = np.array(
                        [
                            j
                            for start, end in zip(edges[:-1], edges[1:], strict=True)
                            for j in sorted(
                                (
                                    start + np.argmin(draws[start:end, i]),
                                    start + np.argmax(draws[start:end, i]),
                                )
                            )
                        ]
                    )
                    curve.setData(indices + 1, draws[indices, i])
            else:
                for i, curve in enumerate(self.trace_curves):
                    curve.setData(np.arange(1, count + 1), draws[:, i])
        elif self.tabs.currentIndex() == 1:
            for i, curve in enumerate(self.hist_curves):
                if len(posterior):
                    values, edges = np.histogram(posterior[:, i], bins=30)
                    curve.setData(edges, values)
                else:
                    curve.clear()
        else:
            for i, parameter in enumerate(self.model.parameters):
                row = [parameter.name, "—", "—", "—", "—"]
                if len(posterior):
                    row[1] = f"{np.mean(posterior[:, i]):.5g}"
                    row[2] = (
                        f"{np.std(posterior[:, i], ddof=1):.5g}"
                        if len(posterior) > 1
                        else "—"
                    )
                    row[3:] = [
                        f"{value:.5g}"
                        for value in np.quantile(posterior[:, i], [0.025, 0.975])
                    ]
                for column, value in enumerate(row):
                    self.summary.setItem(i, column, QTableWidgetItem(value))
        available = len(self.history.draws) if self.history is not None else 0
        self.count_label.setText(
            f"{count:,} / {available:,} samples · {len(posterior):,} after warmup"
        )

    def _start_prediction(self):
        if self.prediction is None and self.prediction_request is not None:
            version, generation, theta = self.prediction_request
            self.prediction_request = None
            self.prediction = (
                version,
                generation,
                self.prediction_executor.submit(
                    validated_prediction, self.model.predict, self.fit_x.copy(), theta
                ),
            )

    def _poll_prediction(self):
        if self.prediction is None or not self.prediction[2].done():
            return
        version, generation, future = self.prediction
        self.prediction = None
        current = (
            generation == self.prediction_generation
            and not self.pending
            and (
                version == self.prediction_version
                or (self.worker is not None and self.worker.poll().state == "running")
            )
        )
        try:
            predicted = future.result()
            if current:
                self.fit_curve.setData(self.fit_x, predicted)
                if self.prediction_error:
                    self.statusBar().showMessage(self.last_state.capitalize() + ".")
                self.prediction_error = ""
        except Exception as exc:
            if current:
                self.fit_curve.clear()
                self.prediction_error = f"Model prediction error: {exc}"
                self.statusBar().showMessage(self.prediction_error)
        if not self.pending:
            self._start_prediction()

    def export_samples(self):
        if self.worker is None:
            return
        history = self.worker.history()
        path, _ = QFileDialog.getSaveFileName(
            self, "Save samples", "samples.csv", "CSV (*.csv)"
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(
                    ["sample", "warmup", *[p.name for p in self.model.parameters]]
                )
                for i, (draw, warmup) in enumerate(
                    zip(history.draws, history.warmup, strict=True), 1
                ):
                    writer.writerow([i, int(warmup), *draw])
            self.statusBar().showMessage(f"Saved {len(history.draws):,} samples.")
        except OSError as exc:
            QMessageBox.warning(self, "Could not save", str(exc))

    def closeEvent(self, event):
        self.prediction_version += 1
        self.prediction_generation += 1
        self.prediction_request = None
        if (self.worker and not self.worker.stop()) or self.prediction is not None:
            self.pending = "close"
            self.statusBar().showMessage("Waiting for the current model evaluation…")
            self._update_controls()
            event.ignore()
            return
        self.timer.stop()
        self.prediction_executor.shutdown(wait=False)
        event.accept()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a local MCMC simulation.")
    parser.add_argument("--data", type=Path, default=ROOT / "data/synthetic_data.csv")
    parser.add_argument(
        "--model", type=Path, help="Trusted Python file exporting model"
    )
    args = parser.parse_args(argv)
    try:
        model = (
            load_model(args.model)
            if args.model
            else linear_regression(
                np.genfromtxt(args.data, delimiter=",", skip_header=1)
            )
        )
    except Exception as exc:
        parser.error(str(exc))
    application = QApplication.instance() or QApplication(sys.argv[:1])
    try:
        window = MainWindow(model)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    window.show()
    return application.exec()
