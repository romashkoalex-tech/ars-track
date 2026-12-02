from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import datetime
from fractions import Fraction
from functools import partial
import math
from pathlib import Path
from threading import Event
import time
import traceback
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSettings, QSignalBlocker, QSize, QThread, QTimer, QUrl, Qt, Signal, Slot
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent, QDesktopServices, QIcon, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
    QInputDialog, QLabel, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QSpinBox, QSplitter, QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from . import APP_AUTHOR, APP_ICON, APP_NAME, __version__, guide_path, splats
from .alignment import METERS_PER_UNIT, SceneAlignment
from .alignment_panel import AlignmentPanel, ROLE_MARKS, UNIT_LABELS
from .camera_gaps import INTERPOLATED_POSE, fill_camera_gaps
from .cube_panel import CubePanel
from .depth import MODEL as DEPTH_MODEL, PREVIEW_FRAMES, depth_preview, video_depth_runtime
from .exporter import export_shot
from .i18n import Message, error_text, pixel, render_text, tr
from .interface import InterfacePreferences, ToolPanels, apply_language, static_text_bindings
from .job_preview import JobFrame, JobNode
from .job_progress import JobProgress, compact_progress_caption, progress_caption
from .local_tools import ROOT, find_blender, find_colmap, find_ffmpeg, find_ffprobe
from .matte import (SAM31_SETUP, ObjectMatte, export_original_matte, load_mattes, matte_path, matte_root, matte_runtime,
                    render_matte, save_mattes)
from .matte_edit import AlphaSettings, BrushStroke, MatteProcessor, ObjectEdits, load_edits, run_trimap_refine, save_edits
from .matte_panel import MattePanel
from .new_project import NewProjectDialog
from .node_editor import NodeEditor
from .node_render import NodeRenderer
from .playback import DECODE_WORKERS, FrameSlider, SplitPlateBuffer, display_size, read_plate, read_preview_plate
from .preview_media import PROXY_EDGE
from .point_track_panel import PointTrackPanel
from .point_tracks import PointTrack, Sample, follow_point, load_point_tracks, write_tracks_csv
from .preview import DEFAULT_QUALITY, PREVIEW_LEVELS
from .project import ShotProject, check_cancel, import_video, write_json
from .project_reset import reset_project_to_footage
from .scene_cubes import SceneCube, export_cubes, load_cubes
from .shot_scene_splitter import ShotSceneSplitter
from .solver import CAMERA_MODELS, solve_shot
from .spatial_tracks import fit_tracks, include_landmarks, landmark_observations, landmark_rows, refine_camera_with_tracks
from .splat_refine import refine_splats
from .theme import THEME_CHOICES, apply_theme, theme_colors
from .ui_icons import icon
from .ui_menus import MenuProfile, identify_command, identify_menu
from .viewer import ErrorTimeline, PlateView
from .viewport import SceneViewport

FPS_CHOICES = (
    ("Из файла", None), ("23,976", "24000/1001"), ("24", "24/1"), ("25", "25/1"),
    ("29,97", "30000/1001"), ("30", "30/1"), ("50", "50/1"),
    ("59,94", "60000/1001"), ("60", "60/1"),
)
GEOMETRY_SOURCES = (("Трек-точки", "tracks"), ("Центры обученных сплатов", "splats"))
_MATTE_PLAYBACK_EDGE = 960


def label(text: str, look: str = "", *, wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    widget.setObjectName(look)
    widget.setWordWrap(wrap)
    return widget


def button(text: str, callback, *, primary: bool = False) -> QPushButton:
    widget = QPushButton(text)
    if primary:
        widget.setObjectName("primary")
    widget.clicked.connect(callback)
    return widget


def combo(options: tuple) -> QComboBox:
    widget = QComboBox()
    for title, value in options:
        widget.addItem(title, value)
    return widget


def checked(text: str, default: bool = True) -> QCheckBox:
    widget = QCheckBox(text)
    widget.setChecked(default)
    return widget


def unique_folder(parent: Path, stem: str) -> Path:
    base = f"{stem}-{datetime.now():%Y%m%d-%H%M%S}"
    index = 1
    while (target := parent / (base if index == 1 else f"{base}-{index}")).exists():
        index += 1
    return target


class Worker(QObject):
    message = Signal(object)
    succeeded = Signal(object)
    failed = Signal(object, str)
    done = Signal()

    def __init__(self, work) -> None:
        super().__init__()
        self.work = work
        self.cancel = Event()

    @Slot()
    def run(self) -> None:
        try:
            result = self.work(self.message.emit, self.cancel)
        except InterruptedError as exc:
            self.failed.emit(error_text(exc), "")
        except Exception as exc:
            self.failed.emit(error_text(exc), traceback.format_exc())
        else:
            self.succeeded.emit(result)
        finally:
            self.done.emit()


@dataclass(frozen=True)
class ToolEdit:
    """A reversible tool command can be applied to a newly mounted editor for the same node."""

    restore: Callable
    before: tuple
    after: tuple

    def apply(self, editor, direction):
        return self.restore(editor, *(self.after if direction else self.before))


class ShotEditingTools:
    """Shot editing operations shared by the full workspace and a single graph tool."""

    def _show_shot_frame(self, index):
        frame = self._solved_frame(index)
        camera = self.solution["cameras"].get(str(frame["camera_id"])) if frame else None
        image = None
        view = self.view_tabs.currentIndex()
        display_preview = (view == 2 or self.play_direction or self._transport_direction
                           or self.slider.isSliderDown() or self._transport_scrub
                           or (hasattr(self, "_preview_project") and self._displayed_index is not None))
        if display_preview:
            self._prime_split(index)
            image = self._split_frames.image(index)
            if image is None:
                image = self.image_cache.get(index)
            if image is None:
                self._plate_retry.start(6)
                if view == 2:
                    self.scene_view.set_shot_frame(frame, camera, defer=True)
                    return
                direction = self._transport_direction or self.play_direction
                available = self._split_frames.previous_ready(index, direction, self._displayed_index,
                                                              self.loop_button.isChecked(), self._playback_bounds())
                if available is None:
                    return
                index, image = available
                frame = self._solved_frame(index)
                camera = self.solution["cameras"].get(str(frame["camera_id"])) if frame else None
            else:
                self._plate_retry.stop()
        else:
            self._plate_retry.stop()
        if self.scene_view is not None:
            self.scene_view.set_shot_frame(frame, camera)
        if view != 0 and self._displayed_index != index and self.scene_view.waiting_for_shot():
            if view == 2 or self.scene_view.displayed_shot_index() == self._displayed_index:
                return
        self._display_plate(index, frame, camera, image)

    def _set_editable_plate(self, index, frame, camera, image):
        self._displayed_index = index
        mask = None
        if self.project.mask_path(index).is_file():
            try:
                mask = self.project.load_mask(index)
            except (OSError, ValueError, RuntimeError) as exc:
                self._message(error_text(exc))
        state = self.result_state
        self.plate.spatial_observations = self.spatial_observations.get(index, ())
        self.plate.set_content(image if image is not None else self._image(index), mask, frame, camera,
                               set(state.get("ignored_tracks", [])), self.project.image_size)

    def _tool_visible(self, kind):
        page = self.matte_tab if kind == "matte" else self.point_tab
        return self.tabs.currentWidget() is page

    def _inspect_plate(self):
        self.mode.setCurrentIndex(0)

    def _show_cube_controls(self):
        self.tabs.setCurrentWidget(self.scene_tab)
        self.scene_tab.ensureWidgetVisible(self.cube_panel)

    def _matte_panel(self, layout=None):
        panel = self.matte_panel = MattePanel()
        self._matte_read = self._matte_jobs = self._matte_requested = None
        self._matte_reads = OrderedDict()
        self._matte_read_timer = QTimer(self, interval=6)
        self._matte_read_timer.timeout.connect(self._read_matte_preview)
        if layout is not None:
            layout.addWidget(panel)
        panel.objects.currentIndexChanged.connect(self._refresh_matte)
        panel.pick.toggled.connect(self._matte_pick)
        panel.prompt_tool.activated.connect(self._select_matte_prompt)
        panel.prompt_radius.valueChanged.connect(self._refresh_matte)
        panel.add.clicked.connect(self._add_matte)
        panel.rename.clicked.connect(self._rename_matte)
        panel.remove.clicked.connect(self._remove_matte)
        panel.add_region.clicked.connect(self._add_matte_region)
        panel.cancel_region.clicked.connect(self._cancel_matte_region)
        panel.clear.clicked.connect(self._clear_matte_prompts)
        panel.preview.clicked.connect(lambda: self._compute_matte(True))
        panel.propagate.clicked.connect(lambda: self._compute_matte(False))
        panel.export.clicked.connect(self._export_object_matte)
        panel.tuning_tabs.currentChanged.connect(self._refresh_matte)
        panel.preview_mode.currentIndexChanged.connect(self._refresh_matte)
        panel.edit_scope.currentIndexChanged.connect(self._refresh_matte)
        panel.original_alpha.toggled.connect(self._refresh_matte)
        panel.refine.toggled.connect(self._refresh_matte)
        for control in panel.settings_controls:
            signal = control.currentIndexChanged if isinstance(control, QComboBox) else control.valueChanged
            signal.connect(self._set_matte_adjustments)
        panel.trimap_tool.currentIndexChanged.connect(self._matte_brush_changed)
        panel.trimap_radius.valueChanged.connect(self._refresh_matte)
        panel.reset_adjustments.clicked.connect(self._reset_matte_adjustments)
        panel.trimap_clear.clicked.connect(self._clear_matte_strokes)
        panel.trimap_refine.clicked.connect(self._refine_matte_strokes)
        return panel

    def _selected_matte(self):
        selected = self.matte_panel.objects.currentData()
        return next((obj for obj in self.object_mattes if obj.id == selected), None)

    def _matte_backend_options(self):
        return {}

    def _matte_backend_runtime(self):
        engine = self._matte_backend_options().get("engine")
        return matte_runtime(engine) if engine else matte_runtime()

    def _matte_take_current(self, obj):
        return True

    def _ready_mattes(self):
        if self.project and self.project.frames:
            first, last = self.project.tracking_range
            return tuple(obj for obj in self.object_mattes if obj.matches(first, last) and self._matte_take_current(obj))
        return ()

    def _refresh_matte(self):
        panel = self.matte_panel
        enabled = self.threads is None and bool(self.project and self.project.frames)
        active = self._tool_visible("matte")
        obj = self._selected_matte()
        index = self._displayed_index
        selected = enabled and obj is not None
        bounds = self.project.tracking_range if obj is not None and self.project and self.project.frames else None
        within = bounds is not None and index is not None and bounds[0] <= index <= bounds[1]
        current = obj is not None and self._matte_take_current(obj)
        ready = current and bounds is not None and obj.matches(*bounds)
        adding = obj is not None and obj.adding_region
        drawable = selected and within
        backend = self._matte_backend_options()
        text_mode = bool(backend.get("text_prompt"))
        prompting = drawable and not text_mode
        runtime = self._matte_backend_runtime() is not None
        edits = self.matte_adjustments.get(obj.id, ObjectEdits()) if obj is not None else ObjectEdits()
        trimap = edits.strokes.get(index, ())
        has_alpha = bool(current and obj.take and index is not None and obj.take.first <= index <= obj.take.last)
        tuning = panel.tuning_tabs.currentWidget() is panel.tuning_page
        editable = drawable and has_alpha
        tool = panel.prompt_tool.currentData()
        panel.add.setEnabled(enabled)
        panel.objects.setEnabled(enabled and bool(self.object_mattes))
        for control in (panel.rename, panel.remove, panel.refine):
            control.setEnabled(selected)
        for control in (panel.pick, panel.prompt_tool, panel.prompt_radius):
            control.setEnabled(prompting)
        panel.prompt_form.setRowVisible(panel.prompt_radius, tool == "brush")
        panel.add_region.setVisible(ready and not adding and not text_mode)
        panel.add_region.setEnabled(selected)
        panel.cancel_region.setVisible(adding)
        panel.cancel_region.setEnabled(selected)
        panel.clear.setEnabled(prompting and obj.has_prompts(index))
        panel.preview.setEnabled(drawable and runtime and (not adding if text_mode else obj.can_render(index, index)))
        title = tr("Добавить к матте" if adding else "Рассчитать матте")
        panel.propagate.setText(title)
        if adding:
            panel.propagate.setToolTip(tr("Рассчитать новую область и добавить её к готовому матте."))
        else:
            panel.propagate.setToolTip(tr("Рассчитать матте по диапазону"))
        panel.propagate.setAccessibleName(panel.propagate.toolTip())
        panel.propagate.setEnabled(selected and runtime and bounds is not None
                                   and (not adding if text_mode else obj.can_render(*bounds)))
        panel.export.setEnabled(enabled and ready)
        panel.edge_width.setEnabled(selected and panel.refine.isChecked())
        for control in panel.edit_controls:
            control.setEnabled(editable)
        panel.trimap_clear.setEnabled(editable and bool(trimap))
        panel.trimap_refine.setEnabled(editable and runtime and any(stroke.kind == "unknown" for stroke in trimap))
        panel.original_alpha.setEnabled(has_alpha)
        self.plate.set_matte_tools(active and prompting and not tuning and panel.pick.isChecked(),
                                  tool, panel.prompt_radius.value(),
                                  panel.trimap_tool.currentData() if active and editable and tuning else None,
                                  panel.trimap_radius.value())
        if active:
            self._show_matte_adjustments(obj, edits, index)
            if not runtime:
                info = tr(SAM31_SETUP if backend else "Установите SAM 2.1 через Setup-Passes.ps1 -Matte.")
            elif obj is None or bounds is None:
                info = tr("Добавьте объект и отметьте его в кадре.")
            elif self.threads is not None:
                info = ""
            elif adding:
                info = tr("Новая область · опорные кадры {0}", len(obj.prompt_frames(*bounds)))
            elif ready:
                info = tr("Матте готово · кадры {0}–{1}", obj.take.first + 1, obj.take.last + 1)
                if tuning and index in edits.frame_settings:
                    info += "\n" + tr("Есть настройки текущего кадра")
            elif obj.take:
                info = tr("Пересчитайте матте для текущих подсказок и диапазона.")
            elif text_mode:
                info = tr("Поиск объектов по текстовой подсказке.")
            else:
                info = tr("Опорные кадры · {0}", len(obj.prompt_frames(*bounds)))
            panel.info.setText(info)
        draft = self.matte_draft
        alpha_path = None
        if active and self.project and has_alpha:
            alpha_path = matte_path(matte_root(self.project), obj, index)
        preview = active and not tuning and obj is not None and draft is not None and draft[:2] == (obj.id, index)
        mode = panel.preview_mode.currentData() if active and tuning else "overlay"
        original = active and tuning and panel.original_alpha.isChecked()
        visible_points, marks = (), ()
        if active and obj is not None and not tuning and not text_mode:
            visible_points = obj.prompt_points.get(index, ())
            marks = tuple(("foreground" if stroke.positive else "background", stroke.radius, stroke.points)
                          for stroke in obj.prompt_strokes.get(index, ()))
        elif self.plate.matte_brush:
            marks = tuple((stroke.kind, stroke.radius, stroke.points) for stroke in trimap)
        max_side = max(1, round(max(self.plate.decode_canvas_size()) * self.plate.devicePixelRatioF()))
        direction = self._transport_direction or self.play_direction
        scrubbing = self._transport_scrub or self.slider.isSliderDown()
        if direction or scrubbing:
            max_side = min(_MATTE_PLAYBACK_EDGE, max_side)
        if self.project and max_side >= max(self.project.image_size):
            max_side = None
        self.plate.set_matte_guides(visible_points, marks)

        if alpha_path and not preview:
            self._queue_matte_preview(alpha_path, obj, index, max_side, original, mode, direction if not scrubbing else 0)
            return

        self._matte_jobs = self._matte_requested = None
        overlay_key = ("draft", id(draft[2]), mode, max_side) if preview else (None, mode)
        if overlay_key != self._matte_overlay_key:
            alpha = None
            if preview:
                try:
                    alpha = cv2.imdecode(np.frombuffer(draft[2], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                    if alpha is not None and max_side and max(alpha.shape) > max_side:
                        ratio = max_side / max(alpha.shape)
                        alpha = cv2.resize(alpha, tuple(max(1, round(edge * ratio)) for edge in alpha.shape[::-1]),
                                           interpolation=cv2.INTER_AREA)
                except cv2.error as exc:
                    self._message(error_text(exc))
            self._set_matte_layer(overlay_key, alpha, mode)

    def _queue_matte_preview(self, alpha_path, obj, index, max_side, original, mode, direction):
        bounds = self.project.tracking_range
        holds = self._matte_takes() if self.matte_adjustments else ()
        scope = (alpha_path.parent, max_side, original, id(self.matte_adjustments), holds, bounds)
        background = self.plate.image.cacheKey() if mode in ("black", "white") else None
        self._matte_requested = (alpha_path.parent, index, mode, scope, background)
        indices = [index]
        if direction:
            for offset in (1, 2):
                nearby = index + offset * direction
                if obj.take.first <= nearby <= obj.take.last:
                    indices.append(nearby)
        self._matte_jobs = scope, obj, max_side, original, indices
        self._read_matte_preview()

    def _set_matte_layer(self, key, alpha, mode):
        if alpha is not None and (alpha.dtype != np.uint16 or alpha.ndim != 2):
            alpha = None
        self._matte_overlay_key = key
        self.plate.set_object_matte(alpha, self.plate.matte_points, mode, self.plate.matte_strokes)

    def _present_matte_read(self):
        wanted = self._matte_requested
        if wanted is None or wanted == self._matte_overlay_key:
            return
        directory, index, mode, scope, _background = wanted
        key = scope, index
        if key in self._matte_reads:
            self._matte_reads.move_to_end(key)
            self._set_matte_layer(wanted, self._matte_reads[key], mode)
        elif self._matte_overlay_key is None or self._matte_overlay_key[:3] != (directory, index, mode):
            if not self.plate.matte_layer.isNull():
                self._set_matte_layer(None, None, mode)

    def _read_matte_preview(self):
        if self._matte_read is not None:
            key, read = self._matte_read
            if read.done():
                self._matte_read = None
                if self._matte_jobs is not None and key[0] == self._matte_jobs[0]:
                    try:
                        alpha = read.result()
                    except (cv2.error, OSError, ValueError, RuntimeError) as exc:
                        alpha = None
                        if self._matte_requested[1] == key[1]:
                            self._message(error_text(exc))
                    self._matte_reads[key] = alpha
                    while len(self._matte_reads) > 8:
                        self._matte_reads.popitem(last=False)
        self._present_matte_read()
        if self._matte_read is None and self._matte_jobs is not None:
            scope, obj, max_side, original, indices = self._matte_jobs
            next_index = next((index for index in indices if (scope, index) not in self._matte_reads), None)
            if next_index is not None:
                render = self._preview_matte_processor().render
                self._matte_read = (scope, next_index), self._plate_pool.submit(
                    render, obj, next_index, max_side=max_side, original=original)
        if self._matte_read is None:
            self._matte_read_timer.stop()
        elif not self._matte_read_timer.isActive():
            self._matte_read_timer.start()

    def _clear_matte_reads(self):
        self._matte_read_timer.stop()
        if self._matte_read is not None:
            self._matte_read[1].cancel()
        self._matte_read = self._matte_jobs = self._matte_requested = None
        self._matte_reads.clear()

    def _matte_takes(self):
        return tuple((obj.id, obj.take) for obj in self.object_mattes if obj.take)

    def _preview_matte_processor(self):
        bounds = self.project.tracking_range
        key = (self.project.directory, bounds, self._matte_takes(), id(self.matte_adjustments))
        if key != self._matte_processor_key:
            paths = {index: self.project.frame_path(index) for index in range(bounds[0], bounds[1] + 1)}
            self._matte_processor = MatteProcessor(matte_root(self.project), paths,
                                                   self.object_mattes, self.matte_adjustments)
            self._matte_processor_key = key
        return self._matte_processor

    def _show_matte_adjustments(self, obj, edits, index):
        panel = self.matte_panel
        settings = edits.settings(index) if panel.edit_scope.currentData() == "frame" else edits.global_settings
        for control, value in ((panel.outline, settings.shift), (panel.feather, settings.feather),
                               (panel.black_level, round(settings.black * 100)),
                               (panel.white_level, round(settings.white * 100)),
                               (panel.chatter, round(settings.chatter * 100))):
            with QSignalBlocker(control):
                control.setValue(value)
        options = [(other.id, other.name) for other in self.object_mattes
                   if other is not obj and other.take is not None]
        panel.set_holdouts(options, settings.holdout)

    def _commit_matte_edits(self, updated):
        previous = self.matte_adjustments
        if updated == previous:
            return True
        try:
            save_edits(matte_root(self.project), updated)
        except (OSError, ValueError) as exc:
            self._problem(error_text(exc))
            self._refresh_matte()
            return False
        self.matte_adjustments = updated
        self._matte_overlay_key = None
        self._refresh_matte()
        self._record_tool_edit(self._commit_matte_edits, (previous,), (updated,))
        return True

    def _update_matte_edits(self, obj, edits):
        self._commit_matte_edits({**self.matte_adjustments, obj.id: edits})

    def _set_matte_adjustments(self, *_):
        panel = self.matte_panel
        obj = self._selected_matte()
        if self.threads or not obj or not obj.take:
            return
        edits = self.matte_adjustments.get(obj.id, ObjectEdits())
        index = self._displayed_index if panel.edit_scope.currentData() == "frame" else None
        black, white = panel.black_level.value(), panel.white_level.value()
        if black >= white:
            if self.sender() is panel.white_level:
                black = white - 1
            else:
                white = black + 1
        settings = AlphaSettings(shift=panel.outline.value(), feather=panel.feather.value(),
                                 black=black / 100, white=white / 100, chatter=panel.chatter.value() / 100,
                                 holdout=panel.holdout.currentData())
        self._update_matte_edits(obj, edits.with_settings(settings, index))

    def _reset_matte_adjustments(self):
        obj = self._selected_matte()
        if obj and not self.threads:
            edits = self.matte_adjustments.get(obj.id, ObjectEdits())
            index = self._displayed_index if self.matte_panel.edit_scope.currentData() == "frame" else None
            self._update_matte_edits(obj, edits.reset_settings(index))

    def _matte_brush_changed(self, *_):
        if self.matte_panel.trimap_tool.currentData() is not None:
            self._pause_play()
            self.plate.hand.setChecked(False)
            self.view_tabs.setCurrentIndex(0)
        self._refresh_matte()

    def _paint_matte_stroke(self, kind, radius, points):
        obj = self._selected_matte()
        index = self._displayed_index
        if obj and index is not None and self.plate.matte_brush and not self.threads:
            self._pause_play()
            self.matte_panel.original_alpha.setChecked(False)
            edits = self.matte_adjustments.get(obj.id, ObjectEdits())
            self._update_matte_edits(obj, edits.with_stroke(index, BrushStroke(kind, radius, points)))

    def _clear_matte_strokes(self):
        obj = self._selected_matte()
        index = self._displayed_index
        if obj and index is not None and not self.threads:
            edits = self.matte_adjustments.get(obj.id, ObjectEdits())
            self._update_matte_edits(obj, edits.clear_strokes(index))

    def _refine_matte_strokes(self):
        project, obj, index = self.project, self._selected_matte(), self._displayed_index
        runtime = self._matte_backend_runtime()
        if (not project or not obj or not obj.take or index is None or self.threads or not runtime
                or not self._matte_take_current(obj)):
            return
        edits = self.matte_adjustments.get(obj.id, ObjectEdits())
        self._start("Рассчитать альфу по кисти", lambda progress, cancel: run_trimap_refine(
            matte_root(project), obj, index, project.frame_path(index), edits, runtime[0],
            progress=progress, cancel=cancel), lambda updated: self._update_matte_edits(obj, updated))

    def _matte_pick(self, enabled):
        if enabled:
            self._pause_play()
            self.plate.hand.setChecked(False)
            self.view_tabs.setCurrentIndex(0)
        self._refresh_matte()

    def _select_matte_prompt(self, _index):
        pick = self.matte_panel.pick
        if pick.isChecked():
            self._matte_pick(True)
        else:
            pick.setChecked(True)

    def _commit_mattes(self, objects, selected):
        previous = self.object_mattes
        previous_selected = self.matte_panel.objects.currentData()
        try:
            save_mattes(self.project, objects)
        except (OSError, ValueError) as exc:
            self._problem(error_text(exc))
            return False
        self.object_mattes = objects
        self.matte_draft = None
        self.matte_panel.set_objects(objects, selected)
        self._refresh()
        self._record_tool_edit(self._commit_mattes, (previous, previous_selected), (objects, selected))
        return True

    def _replace_matte(self, obj):
        return self._commit_mattes([obj if row.id == obj.id else row for row in self.object_mattes], obj.id)

    def _add_matte(self):
        name, accepted = QInputDialog.getText(self, tr("Добавить объект"), tr("Название объекта"))
        if accepted and name.strip():
            obj = ObjectMatte.new(name.strip())
            if self._commit_mattes([*self.object_mattes, obj], obj.id):
                self.matte_panel.pick.setChecked(True)

    def _rename_matte(self):
        obj = self._selected_matte()
        if obj is not None:
            name, accepted = QInputDialog.getText(self, tr("Переименовать объект"), tr("Название объекта"), text=obj.name)
            if accepted and name.strip() and name.strip() != obj.name:
                self._replace_matte(replace(obj, name=name.strip()))

    def _remove_matte(self):
        obj = self._selected_matte()
        if obj is not None:
            self._commit_mattes([row for row in self.object_mattes if row.id != obj.id], None)

    def _add_matte_region(self):
        obj = self._selected_matte()
        if (self.threads or obj is None or obj.adding_region or not obj.matches(*self.project.tracking_range)
                or not self._matte_take_current(obj) or self._matte_backend_options().get("text_prompt")):
            return
        self._pause_play()
        if self._replace_matte(obj.begin_region()):
            self.matte_panel.pick.setChecked(True)

    def _cancel_matte_region(self):
        obj = self._selected_matte()
        if obj is not None and not self.threads and obj.adding_region and self._replace_matte(obj.cancel_region()):
            self.matte_panel.pick.setChecked(False)

    def _place_matte_point(self, x, y, positive):
        obj, index = self._selected_matte(), self._displayed_index
        if self.plate.matte_picking and obj is not None and index is not None:
            self._pause_play()
            self._replace_matte(obj.with_point(index, x, y, positive))

    def _place_matte_stroke(self, tool, radius, positive, points):
        obj, index = self._selected_matte(), self._displayed_index
        if self.plate.matte_picking and obj is not None and index is not None:
            self._pause_play()
            self._replace_matte(obj.with_stroke(index, points, radius, positive, tool))

    def _clear_matte_prompts(self):
        obj, index = self._selected_matte(), self._displayed_index
        if obj is not None and obj.has_prompts(index):
            self._replace_matte(obj.without_prompts(index))

    def _compute_matte(self, preview):
        project, obj = self.project, self._selected_matte()
        if not project or obj is None or self.threads:
            return
        index = self._displayed_index
        bounds = (index, index) if preview else project.tracking_range
        refine = self.matte_panel.refine.isChecked()
        edge_width = self.matte_panel.edge_width.value()
        backend = self._matte_backend_options()
        if (not preview and backend.get("engine") == "sam31" and obj.adding_region
                and not self._matte_take_current(obj)):
            backend = {**backend, "rebuild_take": True}

        def finish(result):
            if preview:
                self.matte_draft = (obj.id, index, result)
                self._matte_overlay_key = None
                self._refresh_matte()
                self._message(Message("Превью матте · кадр {0}", index + 1))
            elif self._replace_matte(result):
                self.matte_panel.pick.setChecked(False)
                self._message(Message("Матте готово · {0}", obj.name))

        self._start("Превью кадра" if preview else "Рассчитать матте по диапазону",
                    lambda progress, cancel: render_matte(project, obj, bounds, refine=refine, edge_width=edge_width, preview=preview,
                                                          progress=progress, cancel=cancel, **backend), finish)

    def _export_object_matte(self):
        project, obj = self.project, self._selected_matte()
        if not project or obj is None or self.threads or not self._matte_take_current(obj):
            return
        preferred = project.subdir("exports")
        preferred.mkdir(parents=True, exist_ok=True)
        selected = QFileDialog.getExistingDirectory(self, tr("Папка для экспорта"), str(preferred))
        if not selected:
            return
        destination = unique_folder(Path(selected), "matte")
        bounds = project.tracking_range

        def finish(path):
            self.recent_export = path
            self._message(Message("Экспорт готов · {0} · {1}", "PNG", path))
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

        self._start("Экспорт PNG по исходнику", lambda progress, cancel: export_original_matte(
            project, obj, bounds, destination, progress=progress, cancel=cancel), finish)

    def _point_track_panel(self, layout=None):
        self.point_panel = panel = PointTrackPanel()
        if layout is not None:
            layout.addWidget(panel)
        panel.add.toggled.connect(lambda active: self._point_mode_changed(panel.add, active))
        panel.place.toggled.connect(lambda active: self._point_mode_changed(panel.place, active))
        panel.tracks.currentIndexChanged.connect(lambda _: self._select_user_point(panel.tracks.currentData()))
        panel.name.editingFinished.connect(self._rename_user_point)
        panel.radius.valueChanged.connect(self._resize_user_area)
        panel.static.toggled.connect(self._mark_user_static)
        panel.backward.clicked.connect(lambda: self._follow_user_point(-1))
        panel.forward.clicked.connect(lambda: self._follow_user_point(1))
        panel.both.clicked.connect(lambda: self._follow_user_point(0))
        panel.remove.clicked.connect(self._remove_user_point)
        panel.export.clicked.connect(self._export_user_points)
        return panel

    def _refresh_user_points(self) -> None:
        panel = self.point_panel
        track = self.user_tracks.get(self.selected_user_track)
        index = self._displayed_index if self.project else None
        bounds = self.project.tracking_range if self.project else None
        enabled = index is not None and not self.threads and not self.plate.image.isNull()
        panel.update_frame(track, index, bounds, enabled, bool(self.user_tracks))
        show = self._tool_visible("tracks")
        points = []
        if show and index is not None:
            for point in self.user_tracks.values():
                if (sample := point.samples.get(index)) is not None:
                    points.append((point, sample, point is track))
        radius = panel.radius.value() if show and enabled and (panel.add.isChecked() or panel.place.isChecked()) else None
        repaint = points or self.plate.user_points or radius is not None or self.plate.user_point_radius is not None
        self.plate.user_points = points
        self.plate.user_point_radius = radius
        if repaint:
            self.plate.update()

    def _point_mode_changed(self, button, active: bool) -> None:
        panel = self.point_panel
        if active:
            self._pause_play()
            self._leave_reference_pick()
            self._inspect_plate()
            if self.view_tabs.currentIndex() == 1:
                self.view_tabs.setCurrentIndex(0)
            other = panel.place if button is panel.add else panel.add
            with QSignalBlocker(other):
                other.setChecked(False)
            if button is panel.place:
                self._restore_point_radius()
            self.plate.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.plate.unsetCursor()
            if button is panel.add:
                self._restore_point_radius()
        self._refresh_user_points()

    def _restore_point_radius(self) -> None:
        track = self.user_tracks.get(self.selected_user_track)
        if track:
            with QSignalBlocker(self.point_panel.radius):
                self.point_panel.radius.setValue(track.radius)

    def _cancel_point_placement(self) -> None:
        panel = self.point_panel
        if panel is None:
            return
        if panel.add.isChecked():
            self._restore_point_radius()
        if self.plate.user_point_radius is not None:
            self.plate.user_point_radius = None
            self.plate.unsetCursor()
            self.plate.update()
        with QSignalBlocker(panel.add), QSignalBlocker(panel.place):
            panel.add.setChecked(False)
            panel.place.setChecked(False)

    def _select_user_point(self, ident) -> None:
        if ident not in self.user_tracks or self.threads:
            return
        self._cancel_point_placement()
        self.selected_user_track = ident
        self.point_panel.update_tracks(self.user_tracks, ident)
        self._show_spatial_status()
        self._refresh_user_points()

    def _place_user_point(self, x: float, y: float) -> None:
        panel, index = self.point_panel, self._displayed_index
        if not self.project or self.threads or index is None or self.plate.user_point_radius is None:
            return
        width, height = self.project.image_size
        if not (0 <= x < width and 0 <= y < height):
            return
        sample = Sample(x, y, True)
        if panel.add.isChecked():
            saved_id = self.project.data.get("point_track_seq", 0)
            ident = max(saved_id if type(saved_id) is int else 0, max(self.user_tracks, default=0)) + 1
            track = PointTrack(ident, "", panel.radius.value(), {index: sample})
        else:
            track = self.user_tracks[self.selected_user_track]
            track = replace(track, samples={**track.samples, index: sample})
        self._cancel_point_placement()
        self._save_user_points({**self.user_tracks, track.id: track}, track.id)

    def _rename_user_point(self) -> None:
        track = self.user_tracks.get(self.selected_user_track)
        value = self.point_panel.name.text().strip()
        if self.project and not self.threads and track and value != track.name:
            updated = replace(track, name=value)
            self._save_user_points({**self.user_tracks, track.id: updated}, track.id)

    def _resize_user_area(self, radius: int) -> None:
        track = self.user_tracks.get(self.selected_user_track)
        if self.project and not self.threads and track and not self.point_panel.add.isChecked() and radius != track.radius:
            updated = replace(track, radius=radius)
            self._save_user_points({**self.user_tracks, track.id: updated}, track.id)
        else:
            self._refresh_user_points()

    def _mark_user_static(self, enabled):
        track = self.user_tracks.get(self.selected_user_track)
        if self.project and not self.threads and track and track.static != enabled:
            self._save_user_points({**self.user_tracks, track.id: replace(track, static=enabled)}, track.id)

    def _update_spatial_points(self):
        for point in self.user_landmarks:
            self.points.pop(point["id"], None)
        self.spatial_fits = fit_tracks(self.solution, self.user_tracks.values())
        self.user_landmarks = landmark_rows(self.user_tracks.values(), self.spatial_fits)
        self.spatial_observations = landmark_observations(self.spatial_fits)
        self.points.update((point["id"], point) for point in self.user_landmarks)
        self.plate.spatial_observations = self.spatial_observations.get(self._displayed_index, ())
        self.plate.update()
        self._show_spatial_status()
        self._show_spatial_overlays()

    def _show_spatial_status(self):
        if self.point_panel is None:
            return
        track = self.user_tracks.get(self.selected_user_track)
        fit = self.spatial_fits.get(track.id) if track else None
        caption = ""
        if track and track.static:
            if fit is None:
                caption = tr("Для получения XYZ рассчитайте камеру.")
            elif fit.xyz is None:
                explanations = {
                    "few_views": "Нужно не меньше трёх измерений на кадрах с позой камеры.",
                    "low_parallax": "Мало параллакса для определения глубины.",
                    "inconsistent": "Измерения не сходятся в одной 3D-точке.",
                }
                caption = tr(explanations[fit.status])
            else:
                unit = self.alignment.unit if self.alignment else None
                xyz = self.alignment.world_points(fit.xyz) if self.alignment else np.asarray(fit.xyz)
                xyz = xyz / METERS_PER_UNIT[unit] if unit else xyz
                caption = tr("XYZ · {0:.5g} / {1:.5g} / {2:.5g} {3}", *xyz, tr(UNIT_LABELS[unit]) if unit else tr("ед."))
                caption += "\n" + tr("Измерения {0}/{1} · RMS {2:.2f} px · параллакс {3:.1f}°",
                                     len(fit.observations), fit.views, fit.rms_px, fit.parallax_deg)
        self.point_panel.spatial.setText(caption)
        self.point_panel.spatial.setVisible(bool(caption))

    def _show_spatial_overlays(self):
        if self.scene_view is None:
            return
        xyz = np.asarray([point["xyz"] for point in self.user_landmarks], dtype=float).reshape(-1, 3)
        for canvas in self.scene_view.canvases.values():
            canvas.user_landmarks = xyz[:0] if self.external_scene else xyz
            canvas.update()

    def _remove_user_point(self) -> None:
        track = self.user_tracks.get(self.selected_user_track)
        if not self.project or self.threads or not track:
            return
        name = self.point_panel.display_name(track)
        answer = QMessageBox.question(self, tr("Удалить 2D-точку"),
                                      tr("Удалить «{0}» со всеми позициями?", name),
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            self._cancel_point_placement()
            tracks = self.user_tracks.copy()
            del tracks[track.id]
            self._save_user_points(tracks, next(iter(tracks), None))

    def _save_user_points(self, tracks, selected) -> bool:
        previous = self.user_tracks, self.selected_user_track
        if tracks == self.user_tracks:
            return True
        try:
            self.project.save_point_tracks(tracks.values())
        except (OSError, ValueError) as exc:
            self.point_panel.update_tracks(self.user_tracks, self.selected_user_track)
            self._refresh_user_points()
            self._problem(error_text(exc))
            return False
        self.user_tracks, self.selected_user_track = tracks, selected
        saved_picks = (self.result_state.get("scene_alignment") or {}).get("picks", {})
        self._update_spatial_points()
        if any(ident < 0 for ident in saved_picks.values() if type(ident) is int):
            self._load_alignment()
        self.point_panel.update_tracks(tracks, selected)
        self._refresh_user_points()
        self._record_tool_edit(self._save_user_points, previous, (tracks, selected))
        return True

    def _follow_user_point(self, direction: int) -> None:
        project = self.project
        track = self.user_tracks.get(self.selected_user_track)
        index = self._displayed_index
        if not project or self.threads or not track or index not in track.samples:
            return

        def finish(result):
            updated, count, gaps = result
            if not self._save_user_points({**self.user_tracks, track.id: updated}, track.id):
                return
            name = self.point_panel.display_name(updated)
            if gaps:
                first_gap = gaps[0]
                self._seek(first_gap)
                self._message(Message("{0} · измерено позиций {1} · потеряно на кадре {2}", name, count, first_gap + 1))
            else:
                self._message(Message("{0} · измерено позиций {1}", name, count))

        self._start("Трекинг 2D-точки", lambda progress, cancel: follow_point(
            project, track, index, direction, progress=progress, cancel=cancel, live=progress), finish, live=True)

    def _export_user_points(self) -> None:
        if not self.project or self.threads or not self.user_tracks:
            return
        selected, _ = QFileDialog.getSaveFileName(self, tr("Экспорт 2D-треков"),
                                                  str(self.project.directory / "point_tracks.csv"), "CSV (*.csv)")
        if selected:
            path = Path(selected)
            if not path.suffix:
                path = path.with_suffix(".csv")
            try:
                write_tracks_csv(path, self.project, self.user_tracks.values())
            except OSError as exc:
                self._problem(error_text(exc))
            else:
                self._message(Message("2D-треки сохранены · {0}", path))

    def _alignment_panel(self, layout):
        layout.addWidget(self._create_cube_panel())
        layout.addWidget(self._create_alignment_panel())

    def _create_cube_panel(self):
        self.cube_panel = CubePanel()
        self.cube_panel.add_requested.connect(self._add_cube)
        self.cube_panel.pick_requested.connect(self._sync_reference_pick)
        self.cube_panel.remove_requested.connect(self._remove_cube)
        self.cube_panel.selected.connect(self._pick_cube)
        self.cube_panel.edited.connect(self._edit_cube)
        self.cube_panel.pivot_changed.connect(self._edit_pivot)
        return self.cube_panel

    def _create_alignment_panel(self):
        self.scene_panel = AlignmentPanel()
        self.scene_panel.pick_changed.connect(self._sync_reference_pick)
        self.scene_panel.apply_requested.connect(self._apply_alignment)
        self.scene_panel.reset_requested.connect(self._reset_alignment)
        self.scene_panel.rotation_changed.connect(self._rotate_alignment)
        return self.scene_panel

    def _leave_reference_pick(self):
        if self.scene_panel is not None and self.scene_panel.active_role:
            self.scene_panel.pick(None)
        if self.cube_panel is not None:
            self.cube_panel.pick.setChecked(False)

    def _sync_reference_pick(self, cube_pick=None):
        panel = self.scene_panel
        if cube_pick and panel is not None and panel.active_role:
            self.scene_panel.pick(None)
        role = panel.active_role if panel is not None else None
        if role and self.cube_panel is not None:
            with QSignalBlocker(self.cube_panel.pick):
                self.cube_panel.pick.setChecked(False)
        active = role is not None or (self.cube_panel is not None and self.cube_panel.pick.isChecked())
        if active:
            self._pause_play()
            if self.view_tabs.currentIndex() != 2:
                self.view_tabs.setCurrentIndex(0)
            self._inspect_plate()
        self.plate.pick_reference = active
        if active:
            self.plate.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.plate.unsetCursor()
        self.plate.reference_marks = {}
        for role, point_id in (panel.draft()["picks"].items() if panel is not None else ()):
            previous = self.plate.reference_marks.get(point_id)
            self.plate.reference_marks[point_id] = (previous + "/" if previous else "") + ROLE_MARKS[role]
        self.plate.update()

    def _load_alignment(self):
        settings = self.result_state.get("scene_alignment") if self.solution else None
        panel = self.scene_panel
        if panel is not None:
            panel.tracks = self.points
        try:
            self.alignment = SceneAlignment.from_settings(settings, self.points) if settings else None
            if panel is not None:
                panel.load(settings)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            self.alignment = None
            if panel is not None:
                panel.load(None)
                panel.saved = settings
                panel.issue = error_text(exc)
                panel.refresh_text()
        self._display_alignment()

    def _display_alignment(self):
        self.plate.alignment = self.alignment
        if self.scene_view is not None:
            self.scene_view.set_alignment(self.alignment if not self.external_scene else None)
        self._display_cubes()
        self._show_spatial_status()

    def _display_cubes(self):
        if self.cube_panel is not None:
            self.cube_panel.show_cubes(self.cubes, self.selected_cube, self.alignment)
        shapes = [(cube.id, cube.tracking_points(self.alignment), cube.handle_length, cube.edges) for cube in self.cubes]
        self.plate.cube_overlay.set_shapes(shapes, self.selected_cube)
        self.plate.update()
        if self._cubes_external != bool(self.external_scene):
            self._show_spatial_overlays()
        self._cubes_external = bool(self.external_scene)
        for canvas in self.scene_view.canvases.values() if self.scene_view is not None else ():
            canvas.cube_overlay.set_shapes(() if self.external_scene else shapes, self.selected_cube)
            canvas.update()

    def _pick_cube(self, cube_id):
        if self.threads or not self.solution:
            return
        if cube_id is None:
            if self.selected_cube is not None:
                self._cube_drag = self.selected_cube = None
                self._display_cubes()
            return
        if not any(cube.id == cube_id for cube in self.cubes):
            return
        self._pause_play()
        self._show_cube_controls()
        self._inspect_plate()
        self._leave_reference_pick()
        self.selected_cube = cube_id
        self._display_cubes()

    def _add_cube(self, center=None):
        if self.threads or not self.solution:
            return
        self._pause_play()
        self.cube_panel.pick.setChecked(False)
        frame = self.plate.frame or {}
        if center is None:
            if self.alignment and "origin" in (self.alignment.picks.keys() | self.alignment.coordinates.keys()):
                center = self.alignment.origin
            else:
                w, h = self.project.image_size
                observations = (o for o in (*frame.get("observations", ()), *self.plate.spatial_observations)
                                if o[0] in self.points and o[0] not in self.plate.ignored)
                nearest = min(observations, key=lambda o: (o[1] - w * .5)**2 + (o[2] - h * .5)**2, default=None)
                center = self.points[nearest[0]]["xyz"] if nearest else self.plate.grid_center
        pose = frame.get("world_from_camera")
        length = (np.linalg.norm(np.asarray(center) - np.asarray(pose)[:3, 3]) * .065
                  if pose is not None else self.plate.grid_radius * .15)
        scale = self.alignment.scale if self.alignment else 1.
        length = float(f"{max(1e-6, length) * scale:.2g}") / scale
        cube_id = max((cube.id for cube in self.cubes), default=0) + 1
        cube = SceneCube(cube_id, center, (length,) * 3, kind=self.cube_panel.shape.currentData())
        self._commit_cubes([*self.cubes, cube], cube.id)

    def _remove_cube(self):
        if self.threads or self.selected_cube is None:
            return
        remaining = [cube for cube in self.cubes if cube.id != self.selected_cube]
        self._commit_cubes(remaining, remaining[-1].id if remaining else None)

    def _edit_cube(self, kind, axis, value):
        if self.threads or self.selected_cube is None:
            return
        self._pause_play()
        cubes = [cube.with_display_value(kind, axis, value, self.alignment)
                 if cube.id == self.selected_cube else cube for cube in self.cubes]
        self._commit_cubes(cubes, self.selected_cube)

    def _edit_pivot(self, pivot):
        if not self.threads and self.selected_cube is not None:
            cubes = [replace(obj, pivot=pivot) if obj.id == self.selected_cube else obj for obj in self.cubes]
            self._commit_cubes(cubes, self.selected_cube)

    def _move_cube(self, cube_id, axis, distance, finish):
        if self.threads or cube_id != self.selected_cube:
            return
        if self._cube_drag is None:
            self._pause_play()
            self._cube_drag = next((cube for cube in self.cubes if cube.id == cube_id), None)
        if self._cube_drag is None:
            return
        moved = self._cube_drag.translated(self.alignment, axis, distance)
        cubes = [moved if cube.id == cube_id else cube for cube in self.cubes]
        if finish:
            before = [self._cube_drag if obj.id == cube_id else obj for obj in self.cubes]
            self._cube_drag = None
            self._commit_cubes(cubes, cube_id, before=before)
        else:
            self.cubes = cubes
            self._display_cubes()

    def _commit_cubes(self, cubes, selected, *, before=None):
        preview = self.preview_mode
        previous = (self.cubes if before is None else before), self.selected_cube
        if previous[0] == cubes:
            if self.cubes != cubes:
                self.cubes = cubes
                self._display_cubes()
            return True
        previous_count = len(self.cubes)
        try:
            self.project.set_test_cubes(cubes, preview=preview)
        except (OSError, ValueError) as exc:
            self.cubes = load_cubes(self.result_state, self.points)
            self._display_cubes()
            self._problem(error_text(exc))
            return False
        self.cubes, self.selected_cube = cubes, selected
        self._display_cubes()
        if previous_count != len(cubes):
            self._refresh()
        self._record_tool_edit(self._restore_cubes, (*previous, preview), (cubes, selected, preview))
        return True

    def _restore_cubes(self, cubes, selected, preview):
        self.project.set_test_cubes(cubes, preview=preview)
        if preview == self.preview_mode:
            self.cubes, self.selected_cube, self._cube_drag = cubes, selected, None
            self._display_cubes()
            self._refresh()
        return True

    def _rotate_alignment(self):
        if self.threads or not self.solution:
            return
        panel = self.scene_panel
        saved = self.result_state.get("scene_alignment")
        options = dict(saved or dict(picks={}, scale_mode="none", unit="m", distance=1.))
        rotation = panel.rotation()
        options.pop("rotation_deg", None)
        if any(rotation):
            options["rotation_deg"] = rotation
        elif not options.get("picks") and not options.get("coordinates"):
            options = None
        try:
            alignment = SceneAlignment.from_settings(options, self.points) if options else None
            self._commit_alignment(options, refresh_draft=False)
        except (OSError, ValueError) as exc:
            panel.set_rotation((saved or {}).get("rotation_deg", (0, 0, 0)))
            panel.issue = error_text(exc)
        else:
            self.alignment, panel.saved, panel.issue = alignment, options, None
            self._display_alignment()
        panel.refresh_text()

    def _ground_grid(self, enabled):
        with QSignalBlocker(self.plate_grid), QSignalBlocker(self.scene_view.grid_button):
            self.plate_grid.setChecked(enabled)
            self.scene_view.grid_button.setChecked(enabled)
        self.plate.show_grid = enabled
        self.scene_view.update_overlays()
        self.plate.update()
        self.preferences.save("ground_grid", enabled)

    def _apply_alignment(self):
        if not self.solution or self.threads:
            return
        settings = self.scene_panel.draft()
        try:
            SceneAlignment.from_settings(settings, self.points)
            self._commit_alignment(settings)
        except (ValueError, OSError) as exc:
            self.scene_panel.issue = error_text(exc)
            self.scene_panel.refresh_text()
            return

    def _reset_alignment(self):
        if not self.solution or self.threads:
            return
        try:
            self._commit_alignment(None)
        except OSError as exc:
            self._problem(error_text(exc))

    def _commit_alignment(self, settings, *, refresh_draft=True):
        preview = self.preview_mode
        previous = self.result_state.get("scene_alignment")
        if previous != settings:
            self.project.set_scene_alignment(settings, preview=preview)
            self._record_tool_edit(self._restore_alignment, (previous, preview), (settings, preview))
        if refresh_draft:
            self._load_alignment()

    def _restore_alignment(self, settings, preview):
        self.project.set_scene_alignment(settings, preview=preview)
        if preview == self.preview_mode:
            self._load_alignment()
        return True

    def _control_values(self) -> dict:
        values = {}
        for key, widget in self._shot_controls.items():
            if isinstance(widget, QComboBox):
                values[key] = widget.currentData()
            elif isinstance(widget, QCheckBox):
                values[key] = widget.isChecked()
            else:
                values[key] = widget.value()
        return values

    def _restore_controls(self, values) -> None:
        if not isinstance(values, dict):
            return
        for key, widget in self._shot_controls.items():
            if key not in values:
                continue
            value = values[key]
            if isinstance(widget, QComboBox):
                if value is None or isinstance(value, (str, int)):
                    index = widget.findData(value)
                    if index >= 0:
                        widget.setCurrentIndex(index)
            elif isinstance(widget, QCheckBox):
                if type(value) is bool:
                    widget.setChecked(value)
            elif type(value) in (int, float) and widget.minimum() <= value <= widget.maximum():
                widget.setValue(int(value) if isinstance(widget, QSpinBox) else value)

    def _record_edit(self, undo, redo):
        self._push_edit((undo, redo))

    def _record_tool_edit(self, restore, before, after):
        self._push_edit(ToolEdit(restore.__func__, before, after))

    def _push_edit(self, entry):
        if self._replaying_edit:
            return
        self._undo.append(entry)
        del self._undo[:-50]
        self._redo.clear()
        self._refresh_history_actions()

    def _replay_edit(self, source, target, direction):
        if not self.project or self.threads or not source:
            return
        self._pause_play()
        entry = source[-1]
        self._replaying_edit = True
        try:
            changed = entry.apply(self, direction) if isinstance(entry, ToolEdit) else entry[direction]()
            if changed:
                target.append(source.pop())
        except (OSError, ValueError, RuntimeError) as exc:
            self._problem(error_text(exc))
        finally:
            self._replaying_edit = False
            self._refresh_history_actions()

    @property
    def result_state(self) -> dict:
        return self.project.result_state(self.preview_mode) if self.project else {}

    def _solved_frame(self, plate_index: int) -> dict | None:
        if self.solution:
            first, last = self.solution["tracking_range"]
            if first <= plate_index <= last:
                return self.solution["frames"][plate_index - first]
        return None

    def _image(self, index: int) -> QImage:
        if index not in self.image_cache:
            self.image_cache[index] = QImage(str(self.project.frame_path(index)))
            if len(self.image_cache) > 5:
                self.image_cache.popitem(last=False)
        else:
            self.image_cache.move_to_end(index)
        return self.image_cache[index]

    def _prime_split(self, index):
        size = display_size(self.project.image_size, self.plate.decode_canvas_size(),
                            self.plate.devicePixelRatioF())
        direction = self._transport_direction or self.play_direction
        if (direction or self.slider.isSliderDown() or self._transport_scrub) and max(size) > PROXY_EDGE:
            size = display_size(self.project.image_size, (PROXY_EDGE, PROXY_EDGE), 1.)
        # A node's editable project shares its owner's plate files.
        source = getattr(self, "_preview_project", None) or self.project
        decoder = partial(read_preview_plate, source_size=source.image_size, proxies=source.subdir("work") / "playback-v1")
        plate_project = getattr(self, "_clip_project", self.project)
        return self._split_frames.request(plate_project, size, index, direction, self.loop_button.isChecked(),
                                          bounds=self._playback_bounds(), decoder=decoder)

    def _mode_changed(self) -> None:
        self._pause_play()
        mode = self.mode.currentData()
        if mode != "inspect":
            self._leave_reference_pick()
            self._cancel_point_placement()
            self._refresh_user_points()
        self.plate.mode = mode
        self.plate.update()
        self.brush.setEnabled(not self.threads and mode in {"mask", "erase"})

    def _set_brush(self, radius: int) -> None:
        self.plate.brush_radius = radius
        self.plate.update()

    def _set_tracks_visible(self, state: bool) -> None:
        self.plate.show_tracks = state
        self.plate.update()

    def _set_mask_visible(self, state: bool) -> None:
        self.plate.show_mask = state
        self.plate.update()

    def _select_track(self, point_id: int, mode: str) -> None:
        if not self.project or not self.solution or self.threads:
            return
        if mode == "reference":
            if point_id in self.points:
                if self.cube_panel is not None and self.cube_panel.pick.isChecked():
                    self._add_cube(self.points[point_id]["xyz"])
                elif self.scene_panel is not None:
                    self.scene_panel.accept_point(point_id)
            return
        data = self.result_state
        if mode == "exclude" and point_id >= 0:
            ignored = set(data.get("ignored_tracks", []))
            if point_id in ignored:
                ignored.remove(point_id)
            else:
                ignored.add(point_id)
            self._commit_exclusions({"ignored_tracks": sorted(ignored), "solve_dirty": True})

    def _save_mask(self, mask: np.ndarray) -> None:
        if self.project and not self.threads and self._displayed_index is not None:
            index = self._displayed_index
            try:
                path = self.project.mask_path(index)
                previous = path.read_bytes() if path.exists() else None
                updated = None
                if not np.all(mask == 255):
                    ok, encoded = cv2.imencode(".png", mask)
                    if not ok:
                        raise RuntimeError(Message("OpenCV не смог сохранить маску."))
                    updated = encoded.tobytes()
                if previous != updated:
                    states = tuple(preview for preview in (False, True) if self.project.solution_path(preview).is_file())
                    flags = {preview: self.project.result_state(preview).get("solve_dirty") for preview in states}
                    dirty = dict.fromkeys(states, True)
                    self._restore_mask(index, updated, dirty)
                    self._record_tool_edit(self._restore_mask, (index, previous, flags), (index, updated, dirty))
            except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                self._problem(error_text(exc))

    def _restore_mask(self, index, payload, dirty):
        path = self.project.mask_path(index)
        previous = path.read_bytes() if path.is_file() else None
        saved = {preview: self.project.result_state(preview).get("solve_dirty") for preview in dirty}
        self.project.save_mask_png(index, payload)
        try:
            self._set_dirty_flags(dirty)
            self.project.save()
        except (OSError, ValueError):
            self._set_dirty_flags(saved)
            self.project.save_mask_png(index, previous)
            raise
        self._show_frame(self.slider.value())
        self._refresh()
        return True

    def _set_dirty_flags(self, flags):
        for preview, flag in flags.items():
            state = self.project.result_state(preview)
            if flag is None:
                state.pop("solve_dirty", None)
            else:
                state["solve_dirty"] = flag

    def _clear_mask(self) -> None:
        if self.project and not self.threads:
            self._save_mask(np.full(self.project.image_size[::-1], 255, np.uint8))

    def _clear_exclusions(self) -> None:
        if self.project and not self.threads:
            self._commit_exclusions({"ignored_tracks": [], "excluded_observations": {},
                                     "solve_dirty": self.solution is not None})

    def _commit_exclusions(self, edits):
        preview = self.preview_mode
        previous = {key: self.result_state.get(key) for key in edits}
        try:
            self._restore_exclusions(edits, preview)
        except (OSError, ValueError) as exc:
            self._problem(error_text(exc))
            return
        self._record_tool_edit(self._restore_exclusions, (previous, preview), (edits, preview))

    def _restore_exclusions(self, edits, preview):
        values = {key: value for key, value in edits.items() if value is not None}
        self.project._update_scene_settings(values, tuple(edits.keys() - values.keys()), preview)
        if preview == self.preview_mode:
            self._show_frame(self.slider.value())
            self._refresh()
        return True

    def _next_gap(self) -> None:
        gaps = [frame["plate_index"] for frame in self.solution["frames"] if frame["world_from_camera"] is None]
        if gaps:
            self.slider.setValue(next((gap for gap in gaps if gap > self.slider.value()), gaps[0]))

    def _largest_error(self) -> None:
        frames = [frame for frame in self.solution["frames"] if frame.get("p95_error_px") is not None]
        if frames:
            self.slider.setValue(max(frames, key=lambda frame: frame["p95_error_px"])["plate_index"])


class MainWindow(ShotEditingTools, QMainWindow):
    def __init__(self, projects: Path | None = None, *, settings: QSettings | None = None) -> None:
        super().__init__()
        self.preferences = InterfacePreferences(settings)
        self.log_entries = deque(maxlen=300)
        self.last_message = None
        self.projects = (projects or ROOT / "projects").resolve()
        self.project: ShotProject | None = None
        self.solution: dict | None = None
        self.alignment: SceneAlignment | None = None
        self.cubes = []
        self.selected_cube = None
        self._cube_drag = None
        self._cubes_external = False
        self.user_tracks: dict[int, PointTrack] = {}
        self.object_mattes = []
        self.matte_adjustments = {}
        self._matte_processor_key = self._matte_processor = None
        self.matte_draft = self._matte_overlay_key = None
        self.selected_user_track: int | None = None
        self.spatial_fits, self.spatial_observations, self.user_landmarks = {}, {}, []
        self.points: dict[int, dict] = {}
        self._undo, self._redo = [], []
        self._replaying_edit = False
        self.image_cache: OrderedDict[int, QImage] = OrderedDict()
        self.threads: tuple[QThread, Worker] | None = None
        self.on_success = None
        self._job_progress: JobProgress | None = None
        self._job_timer = QTimer(self, interval=750)
        self._job_timer.timeout.connect(self._update_job_progress)
        self._job_completion_timer = QTimer(self, singleShot=True, interval=1800)
        self._job_completion_timer.timeout.connect(self._hide_job_progress)
        self._pending_close: tuple[str, QMessageBox.StandardButton] | None = None
        self._close_dialog_open = False
        self._deferred_job_success = None
        self.recent_export: Path | None = None
        self.external_scene: Path | None = None
        self.play_start = 0.0
        self.play_first = 0
        self.play_direction = 0
        self._playback_range: tuple[int, int] | None = None
        self.preview_quality = DEFAULT_QUALITY
        self._live_job = False
        self._live_request = self._live_read = self._live_previous_view = None
        self._live_timer = QTimer(self, interval=16)
        self._live_timer.timeout.connect(self._present_live)
        self._icon_bindings = []
        self._tab_icons = []
        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._play_tick)
        self.resize(1440, 900)
        self.setMinimumSize(930, 630)
        self.setWindowIcon(QIcon(str(APP_ICON)))
        apply_theme(QApplication.instance(), self.preferences.theme)
        self._build()
        self._shot_controls = {name: getattr(self, name) for name in (
            "camera_model", "focal", "feature_size", "use_gpu", "blender_fbx", "blender_native",
            "after_effects", "cinema4d", "export_cloud", "geometry_source", "export_cubes",
            "export_plate", "export_stmaps", "export_depth", "export_mattes",
            "splat_steps", "splat_limit", "splat_pixel_limit",
            "tracks_visible", "mask_visible", "brush",
        )}
        self._shot_controls["splat_radius"] = self.scene_view.splat_size
        self._shot_controls["matte_edge_width"] = self.matte_panel.edge_width
        self._control_defaults = self._control_values()
        self.static_text = static_text_bindings(self)
        self._menu_profile = MenuProfile(self)
        self._menu_labels = self._menu_profile.apply()
        self._apply_language()

    def _settings_menu(self) -> None:
        self.settings_menu = identify_menu(self.menuBar().addMenu("Настройки"), "settings")
        for key, title, choices, callback in (
            ("theme", "Тема", THEME_CHOICES, self._change_theme),
            ("language", "Язык", (("Русский", "ru"), ("English", "en")), self._change_language),
            ("graph_layout", "Раскладка графа",
             (("Снизу · слева направо", "horizontal"), ("Сбоку · сверху вниз", "vertical")), self._change_graph_layout),
        ):
            menu = identify_menu(self.settings_menu.addMenu(title), f"settings.{key}")
            group = QActionGroup(menu)
            for caption, value in choices:
                action = identify_command(menu.addAction(caption), f"settings.{key}.{value}")
                action.setData(value)
                action.setCheckable(True)
                group.addAction(action)
                action.setChecked(value == getattr(self.preferences, key))
            group.triggered.connect(lambda action, apply=callback: apply(action.data()))

    def _about(self) -> None:
        dialog = QMessageBox(self)
        dialog.setWindowTitle(tr("Об AR:S_Track"))
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setIconPixmap(self.windowIcon().pixmap(64, 64))
        dialog.setText(APP_NAME)
        dialog.setInformativeText("\n".join((
            tr("Версия {0}", __version__), tr("Автор · {0}", APP_AUTHOR),
            "", tr("Трекинг 3D-камеры и реконструкция сцены для VFX."),
        )))
        dialog.setStandardButtons(QMessageBox.StandardButton.Ok)
        dialog.exec()

    def _open_guide(self) -> None:
        path = guide_path(self.preferences.language)
        if not path.is_file() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self._problem(Message("Не удалось открыть руководство пользователя. Файл — {0}", path))

    def _change_theme(self, theme: str) -> None:
        if theme != self.preferences.theme:
            self.preferences.theme = theme
            apply_theme(QApplication.instance(), theme)
            self._refresh_chrome_icons()
            self.scene_view.refresh_theme()
            self.plate.update()
            self.node_editor.refresh_appearance()
            self.timeline.update()
            self.preferences.save("theme", theme)

    def _change_language(self, language: str) -> None:
        if language != self.preferences.language:
            self.preferences.language = language
            self._apply_language()
            self.preferences.save("language", language)

    def _change_graph_layout(self, layout: str) -> None:
        if layout != self.preferences.graph_layout:
            self.preferences.graph_layout = layout
            self.node_editor.set_vertical_graph(layout == "vertical")
            self.preferences.save("graph_layout", layout)

    def refresh_interface_profile(self) -> None:
        self._menu_labels = self._menu_profile.apply()
        self.node_editor.reload_catalog(refresh=False)
        self._apply_language()

    def _apply_language(self) -> None:
        self.setLocale(apply_language(QApplication.instance(), self.preferences.language))
        self.setWindowTitle(tr("{0} {1} — 3D-трекинг камеры", APP_NAME, __version__))
        for setter, source in self.static_text:
            setter(tr(source))
        for setter, source in self._menu_labels:
            setter(tr(source))
        self._refresh_chrome_icons()
        self.tabs.bar.setTabToolTip(self.tabs.indexOf(self.point_tab), tr("2D-треки"))
        self.scene_panel.refresh_text()
        self.cube_panel.show_cubes(self.cubes, self.selected_cube, self.alignment)
        self.scene_view.refresh_language()
        self.node_editor.refresh_appearance()
        self.point_panel.update_tracks(self.user_tracks, self.selected_user_track)
        self.plate.update()
        self._show_spatial_status()
        self._refresh()
        if self.project and self.project.frames:
            index = self.slider.value()
            self._frame_caption(index, self._solved_frame(index))
        if self.last_message is not None:
            self._status_message(self.last_message)
        self._update_job_progress()
        if self.log_entries:
            scroll = self.log.verticalScrollBar()
            at_end, old_value = scroll.value() == scroll.maximum(), scroll.value()
            self.log.setPlainText("\n".join(self._render_message(entry) for entry in self.log_entries))
            scroll.setValue(scroll.maximum() if at_end else old_value)

    def _build(self) -> None:
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setCentralWidget(central)
        self.file_menu = identify_menu(self.menuBar().addMenu("Файл"), "file")
        for key, text, accelerator, callback in (
            ("new", "Новый проект…", "Ctrl+N", self._new_project),
            ("import", "Импортировать видео…", "Ctrl+I", self._import),
            ("open", "Открыть проект…", "Ctrl+O", self._open),
            ("save", "Сохранить проект", "Ctrl+S", self._save_project),
            ("close", "Закрыть проект", "Ctrl+W", self._close_project),
            ("open_splats", "Открыть сплат-сцену PLY…", "", self._open_ply),
            ("projects", "Папка для новых проектов…", "", self._choose_output_root),
        ):
            action = identify_command(QAction(text, self), f"file.{key}")
            if accelerator:
                action.setShortcut(accelerator)
            action.triggered.connect(callback)
            self.file_menu.addAction(action)
            if accelerator == "Ctrl+S":
                self.save_action = action
            elif accelerator == "Ctrl+W":
                self.close_project_action = action
        self.reset_results_action = identify_command(
            self.file_menu.addAction("Очистить кэш и результаты…", self._reset_project_results), "file.reset_results")
        self.file_menu.addSeparator()
        self.exit_action = identify_command(self.file_menu.addAction("Выход"), "file.exit")
        self.exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        self.exit_action.triggered.connect(self.close)
        self.edit_menu = identify_menu(self.menuBar().addMenu("Правка"), "edit")
        self.undo_action = identify_command(self.edit_menu.addAction("Отменить действие"), "edit.undo")
        self.redo_action = identify_command(self.edit_menu.addAction("Повторить действие"), "edit.redo")
        self.undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.undo_action.triggered.connect(lambda: self._replay_edit(self._undo, self._redo, 0))
        self.redo_action.triggered.connect(lambda: self._replay_edit(self._redo, self._undo, 1))
        self._settings_menu()
        self.about_menu = identify_menu(self.menuBar().addMenu("О программе"), "about")
        self.guide_action = identify_command(self.about_menu.addAction("Руководство пользователя"), "about.guide")
        self.guide_action.setShortcut("F1")
        self.guide_action.triggered.connect(self._open_guide)
        self.about_action = identify_command(self.about_menu.addAction("Об AR:S_Track…"), "about.info")
        self.about_action.triggered.connect(self._about)

        header = QFrame(objectName="header")
        row = QHBoxLayout(header)
        row.setContentsMargins(18, 11, 17, 11)
        row.setSpacing(11)
        self.brand_icon = QLabel()
        row.addWidget(self.brand_icon)
        row.addWidget(label(APP_NAME, "product"))
        separator = QFrame(objectName="hairline")
        separator.setFixedSize(1, 18)
        row.addWidget(separator)
        self.clip_name = label("Проект не открыт", "muted")
        self.clip_name.setTextFormat(Qt.TextFormat.PlainText)
        self.clip_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.clip_name, 1)
        self.open_button = self._with_icon(button("Открыть проект", self._open), "folder")
        self.open_button.setObjectName("headerAction")
        self.import_button = self._with_icon(button("Импорт видео", self._import, primary=True), "film", primary=True)
        row.addWidget(self.open_button)
        row.addWidget(self.import_button)
        layout.addWidget(header)

        split = QSplitter(Qt.Orientation.Horizontal, objectName="workspace")
        split.setContentsMargins(8, 8, 8, 8)
        split.setHandleWidth(8)
        split.setChildrenCollapsible(False)
        self.workspace_pages = QStackedWidget()
        self.shot_workspace = self._make_viewer()
        self.workspace_pages.addWidget(self.shot_workspace)
        self.node_editor = self._make_node_editor()
        self.node_editor.set_vertical_graph(self.preferences.graph_layout == "vertical")
        self.node_editor.plate.open_requested.connect(self._open)
        self.node_editor.plate.import_requested.connect(self._import)
        self.node_editor.plate.video_dropped.connect(self._import_dropped)
        self.node_editor.error.connect(lambda value: self._problem(
            error_text(value) if isinstance(value, BaseException) else value))
        self.node_editor.graph_changed.connect(self._record_graph_edit)
        self.node_editor.frame_presented.connect(self._present_node_frame)
        self.node_editor.depth_requested.connect(self._build_node_depth)
        self.node_editor.matte_requested.connect(self._open_node_matte)
        self.node_editor.export_requested.connect(self._export_node_png)
        self.workspace_pages.addWidget(self.node_editor)
        split.addWidget(self.workspace_pages)
        split.addWidget(self._make_tools())
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([1060, 376])
        self.workspace_navigation = navigation = QFrame(objectName="workspaceNavigation")
        navigation_row = QHBoxLayout(navigation)
        navigation_row.setContentsMargins(8, 5, 8, 0)
        navigation_row.addWidget(self.tabs.bar)
        layout.addWidget(navigation)
        layout.addWidget(split, 1)

        status = QFrame(objectName="status")
        status_column = QVBoxLayout(status)
        status_column.setContentsMargins(16, 7, 16, 8)
        line = QHBoxLayout()
        self.ready_icon = QLabel()
        line.addWidget(self.ready_icon)
        self.status = label("Готов к импорту", "muted")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        line.addWidget(self.status, 1)
        self.job_progress_row = QWidget(status)
        progress_line = QHBoxLayout(self.job_progress_row)
        progress_line.setContentsMargins(0, 0, 0, 0)
        progress_line.setSpacing(7)
        self.activity = QProgressBar()
        self.activity.setRange(0, 0)
        self.activity.setTextVisible(False)
        self.activity.setFixedWidth(92)
        self.activity.setFixedHeight(8)
        self.activity.hide()
        progress_line.addWidget(self.activity)
        self.job_progress_label = label("", "muted")
        self.job_progress_label.setTextFormat(Qt.TextFormat.PlainText)
        self.job_progress_label.hide()
        progress_line.addWidget(self.job_progress_label)
        self.job_progress_row.hide()
        self.live_preview = checked("Превью в кадре")
        self.live_preview.setToolTip("Показывать измерения и промежуточные кадры текущего расчёта поверх видео.")
        self.live_preview.toggled.connect(lambda enabled: None if enabled else self._clear_live())
        self.live_preview.hide()
        line.addWidget(self.live_preview)
        self.cancel_button = button("Отменить", self._cancel)
        self.cancel_button.hide()
        line.addWidget(self.cancel_button)
        line.addWidget(self.job_progress_row)
        self.log_button = self._with_icon(button("Журнал", self._toggle_log), "log")
        self.log_button.setCheckable(True)
        line.addWidget(self.log_button)
        status_column.addLayout(line)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(300)
        self.log.setFixedHeight(115)
        self.log.hide()
        status_column.addWidget(self.log)
        layout.addWidget(status)
        self._refresh_chrome_icons()

    def _make_node_editor(self):
        return NodeEditor()

    def _with_icon(self, button_widget, name, *, primary=False, size=17):
        self._icon_bindings.append((button_widget, name, primary, size))
        button_widget.setIconSize(QSize(size, size))
        return button_widget

    def _refresh_chrome_icons(self):
        colors = theme_colors()
        for widget, name, primary, size in self._icon_bindings:
            widget.setIcon(icon(name, size, colors["on_primary"] if primary else None))
        for tabs, names in self._tab_icons:
            for index, name in enumerate(names):
                tint = colors["primary"] if tabs.currentIndex() == index else colors["muted"]
                tabs.setTabIcon(index, icon(name, 15, tint))
            for scroll in tabs.findChildren(QToolButton):
                if scroll.objectName() in ("ScrollLeftButton", "ScrollRightButton"):
                    left = scroll.objectName() == "ScrollLeftButton"
                    scroll.setArrowType(Qt.ArrowType.NoArrow)
                    scroll.setIconSize(QSize(14, 14))
                    scroll.setIcon(icon("prev" if left else "next", 14))
                    scroll.setToolTip(tr("Предыдущие вкладки" if left else "Следующие вкладки"))
        self.brand_icon.setPixmap(icon("track", 29, colors["primary"]).pixmap(29, 29))
        self.ready_icon.setPixmap(icon("check", 16, "#90bb54").pixmap(16, 16))
        self.plate.refresh_icons()

    def _make_viewer(self) -> QWidget:
        self._displayed_index = None
        self._preview_warm_until = 0.
        self._transport_direction = 0
        self._transport_scrub = False
        self._plate_pool = ThreadPoolExecutor(max_workers=DECODE_WORKERS, thread_name_prefix="shot-frame")
        self._split_frames = SplitPlateBuffer(self._plate_pool)
        self._split_warming = False
        self._plate_retry = QTimer(self, singleShot=True, interval=6)
        self._plate_retry.timeout.connect(self._update_synced_plate)
        viewer = QWidget()
        viewer_layout = QVBoxLayout(viewer)
        viewer_layout.setContentsMargins(0, 0, 0, 0)
        viewer_layout.setSpacing(3)
        self.view_tabs = QTabWidget(objectName="viewTabs")
        viewer_layout.addWidget(self.view_tabs, 1)
        self.plate_panel = plate_panel = QFrame(objectName="plateCard")
        column = QVBoxLayout(plate_panel)
        column.setContentsMargins(1, 1, 1, 1)
        self.plate = PlateView()
        self.plate.mask_edited.connect(self._save_mask)
        self.plate.resized.connect(self._split_plate_resized)
        self.plate.track_chosen.connect(self._select_track)
        self.plate.cube_chosen.connect(self._pick_cube)
        self.plate.cube_moved.connect(self._move_cube)
        self.plate.point_placed.connect(self._place_user_point)
        self.plate.point_selected.connect(self._select_user_point)
        self.plate.matte_point.connect(self._place_matte_point)
        self.plate.matte_prompt_stroke.connect(self._place_matte_stroke)
        self.plate.matte_stroke.connect(self._paint_matte_stroke)
        self.plate.open_requested.connect(self._open)
        self.plate.import_requested.connect(self._import)
        self.plate.video_dropped.connect(self._import_dropped)
        self.plate.zoom_changed.connect(self._preview_zoom_changed)
        column.addWidget(self.plate, 1)

        self.playback_panel = QFrame(objectName="playbackCard")
        self.playback_footer = footer = QVBoxLayout(self.playback_panel)
        footer.setContentsMargins(9, 7, 9, 7)
        footer.setSpacing(6)
        viewer_layout.addWidget(self.playback_panel)
        self.plate_tools = QWidget()
        tools = QHBoxLayout(self.plate_tools)
        tools.setContentsMargins(0, 0, 0, 0)
        self.mode = combo((
            ("Просмотр", "inspect"), ("Рисовать маску", "mask"), ("Стирать маску", "erase"),
            ("Исключить трек", "exclude"),
        ))
        self.mode.currentIndexChanged.connect(self._mode_changed)
        tools.addWidget(self.mode)
        self.brush = QSpinBox()
        self.brush.setRange(2, 350)
        self.brush.setValue(32)
        self.brush.setSuffix(" px")
        self.brush.setToolTip("Радиус кисти в исходных пикселях")
        self.brush.valueChanged.connect(self._set_brush)
        tools.addWidget(self.brush)
        self.tracks_visible = checked("Точки")
        self.mask_visible = checked("Маска")
        self.plate_grid = checked("Сетка", self.preferences.flag("ground_grid"))
        self.plate_grid.setToolTip("Сетка плоскости XY")
        self.tracks_visible.toggled.connect(self._set_tracks_visible)
        self.mask_visible.toggled.connect(self._set_mask_visible)
        tools.addWidget(self.tracks_visible)
        tools.addWidget(self.mask_visible)
        tools.addWidget(self.plate_grid)
        tools.addStretch()
        footer.addWidget(self.plate_tools)

        self.transport = QWidget()
        transport = QHBoxLayout(self.transport)
        transport.setContentsMargins(8, 5, 8, 5)
        transport.setSpacing(4)
        def transport_button(glyph, title, callback, toggle=False):
            control = self._with_icon(button("", callback), glyph, size=16)
            control.setObjectName("transport")
            control.setFixedWidth(32)
            control.setMinimumHeight(27)
            control.setToolTip(title)
            control.setAccessibleName(title)
            control.setCheckable(toggle)
            transport.addWidget(control)
            return control
        self.back = transport_button("prev", "Предыдущий кадр", lambda: self._seek(self.slider.value() - 1))
        self.reverse_play = transport_button("rewind", "Воспроизвести назад", lambda: self._start_play(-1), True)
        self.pause_button = transport_button("pause", "Пауза", self._pause_play)
        self.stop_button = transport_button("stop", "Стоп · к началу диапазона", self._rewind_play)
        self.play = transport_button("play", "Воспроизвести вперёд", lambda: self._start_play(1), True)
        self.forward = transport_button("next", "Следующий кадр", lambda: self._seek(self.slider.value() + 1))
        self.loop_button = transport_button("loop", "Зациклить выбранный диапазон", self._set_loop, True)
        self.loop_button.setChecked(self.preferences.flag("loop"))
        self.slider = FrameSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._show_frame)
        self.slider.sliderPressed.connect(self._pause_play)
        self.slider.sliderReleased.connect(lambda: self._show_frame(self.slider.value()))
        self.slider.actionTriggered.connect(lambda _: self.play_direction and self._pause_play())
        transport.addWidget(self.slider, 1)
        self.frame_text = label("—", "frameNumber")
        self.frame_text.setMinimumWidth(44)
        transport.addWidget(self.frame_text)
        footer.addWidget(self.transport)

        self.timeline = ErrorTimeline()
        self.timeline.frame_clicked.connect(self._seek)
        footer.addWidget(self.timeline)
        self.frame_quality = label("График P95 и пропусков", "muted")
        footer.addWidget(self.frame_quality)
        self.scene_view = SceneViewport()
        for canvas in self.scene_view.canvases.values():
            canvas.cube_chosen.connect(self._pick_cube)
            canvas.cube_moved.connect(self._move_cube)
        self.scene_view.shot_presented.connect(self._show_synced_plate)
        self.scene_view.follow_button.toggled.connect(self._update_synced_plate)
        def mount():
            host = QWidget()
            container = QVBoxLayout(host)
            container.setContentsMargins(0, 0, 0, 0)
            return host
        self.single_plate, self.single_scene, self.split_scene = (mount() for _ in range(3))
        self.single_plate.layout().addWidget(plate_panel)
        self.single_scene.layout().addWidget(self.scene_view)
        self.split_view = ShotSceneSplitter()
        self.split_view.addWidget(self.split_scene)
        self.split_view.bind_scene(self.scene_view)
        self.view_tabs.addTab(self.single_plate, "Шот")
        self.view_tabs.addTab(self.single_scene, "3D-сцена")
        self.view_tabs.addTab(self.split_view, "Шот + 3D")
        self._tab_icons.append((self.view_tabs.tabBar(), ("shot", "cube", "stack")))
        self.scene_view.quad_button.setChecked(self.preferences.flag("quad_view"))
        self.scene_view.quad_button.toggled.connect(lambda enabled: self.preferences.save("quad_view", enabled))
        self.scene_view.grid_button.setChecked(self.plate_grid.isChecked())
        self.plate.show_grid = self.plate_grid.isChecked()
        self.plate_grid.toggled.connect(self._ground_grid)
        self.scene_view.grid_button.toggled.connect(self._ground_grid)
        self.view_tabs.currentChanged.connect(self._view_changed)

        self.marker_controls = QWidget()
        markers = QHBoxLayout(self.marker_controls)
        markers.setContentsMargins(3, 0, 6, 2)
        markers.setSpacing(5)
        self.marker_label = label("Маркеры", "muted")
        markers.addWidget(self.marker_label)
        self.point_shape = combo((("Круг", "circle"), ("Квадрат", "square"), ("Ромб", "diamond")))
        self.point_shape.setAccessibleName("Форма трек-точек")
        self.point_shape.setToolTip("Форма трек-точек на кадре и в 3D")
        markers.addWidget(self.point_shape)
        self.point_size = QSpinBox()
        self.point_size.setRange(1, 24)
        self.point_size.setValue(5)
        self.point_size.setKeyboardTracking(False)
        self.point_size.setSuffix(" px")
        self.point_size.setAccessibleName("Размер трек-точек")
        self.point_size.setToolTip("Диаметр трек-точек на экране")
        markers.addWidget(self.point_size)
        self.view_tabs.setCornerWidget(self.marker_controls)
        self.point_size.valueChanged.connect(self._point_style_changed)
        self.point_shape.currentIndexChanged.connect(self._point_style_changed)
        self.scene_view.mode_combo.currentIndexChanged.connect(self._marker_controls_visibility)
        return viewer

    def _make_tools(self) -> QWidget:
        frame = QFrame(objectName="inspectorCard")
        outer = QVBoxLayout(frame)
        outer.setContentsMargins(6, 5, 6, 5)
        frame.setMinimumWidth(327)
        frame.setMaximumWidth(470)
        self.tabs = ToolPanels()
        outer.addWidget(self.tabs)
        for tab, setup in (("Камера", self._track_panel), ("2D-треки", self._point_track_panel),
                           ("Сцена", self._alignment_panel), ("Сплаты", self._splat_panel),
                           ("Матте", self._matte_panel), ("Ноды", self._nodes_panel), ("Экспорт", self._export_panel)):
            area = QScrollArea(widgetResizable=True, objectName="inspectorScroll")
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            content = QWidget(objectName="inspectorPage")
            column = QVBoxLayout(content)
            column.setContentsMargins(14, 14, 14, 14)
            column.setSpacing(10)
            setup(column)
            column.addStretch(1)
            area.setWidget(content)
            self.tabs.addTab(area, tab)
            if tab == "2D-треки":
                self.point_tab = area
            elif tab == "Сцена":
                self.scene_tab = area
            elif tab == "Матте":
                self.matte_tab = area
            elif tab == "Ноды":
                self.nodes_tab = area
        self.tabs.currentChanged.connect(self._tool_tab_changed)
        self._tab_icons.append((self.tabs.bar, ("camera", "target", "cube", "splats", "matte", "nodes", "export")))
        return frame

    def _tool_tab_changed(self) -> None:
        self._refresh_chrome_icons()
        self._leave_reference_pick()
        self._cancel_point_placement()
        self._refresh_user_points()
        if self.tabs.currentWidget() is not self.matte_tab:
            self.matte_panel.pick.setChecked(False)
        self._refresh_matte()
        nodes = self.tabs.currentWidget() is self.nodes_tab
        if nodes != self.node_editor.active:
            self._pause_play()
            self._plate_retry.stop()
            if nodes:
                self.node_editor.mount_transport(self.transport)
                self.workspace_pages.setCurrentWidget(self.node_editor)
                self.node_editor.set_active(True)
                self._refresh_nodes(video_depth_runtime() is not None)
            else:
                self.node_editor.set_active(False)
                self.playback_footer.insertWidget(1, self.transport)
                self.workspace_pages.setCurrentWidget(self.shot_workspace)
            self.transport.show()
            self._show_frame(self.slider.value())

    def _nodes_panel(self, layout):
        layout.addWidget(self.node_editor.inspector)

    def _node_meter_scale(self):
        return self.alignment.scale if self.alignment and self.alignment.unit else None

    def _refresh_nodes(self, depth_runtime):
        if self.node_editor.active:
            self.node_editor.update_inputs(self.solution, self._node_meter_scale(), self.object_mattes,
                                           self.matte_adjustments, idle=self.threads is None,
                                           depth_runtime=depth_runtime)
        else:
            self.node_editor.set_idle(self.threads is None)

    def _record_graph_edit(self, before, after):
        self._record_edit(lambda: self.node_editor.commit_graph(before, record=False),
                          lambda: self.node_editor.commit_graph(after, record=False))

    def _present_node_frame(self, index):
        self._displayed_index = index
        self._frame_caption(index, self._solved_frame(index))

    def _open_node_matte(self, object_id):
        if not self.project or self.threads:
            return
        if not object_id and self.object_mattes:
            object_id = next(iter(self._ready_mattes()), self.object_mattes[0]).id
        self.view_tabs.setCurrentIndex(0)
        self.tabs.setCurrentWidget(self.matte_tab)
        if object_id and self.matte_panel.objects.findData(object_id) >= 0:
            self.matte_panel.objects.setCurrentIndex(self.matte_panel.objects.findData(object_id))

    def _node_job_renderer(self):
        return NodeRenderer(self.project, self.solution, meter_scale=self._node_meter_scale(),
                            objects=self.object_mattes, edits=self.matte_adjustments)

    def _build_node_depth(self):
        if self.threads or not self.project or not self.project.frames:
            return
        renderer = self._node_job_renderer()

        def finish(status):
            self.node_editor.depth_saved()
            self._message(Message("Глубина готова · кадры {0}–{1}", status.first + 1, status.last + 1))

        self._start("Рассчитать карту глубины", renderer.build_depth, finish)

    def _export_node_png(self, ident):
        if self.threads or not self.project or not self.project.frames:
            return
        preferred = self.project.subdir("exports")
        try:
            preferred.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._problem(error_text(exc))
            return
        selected = QFileDialog.getExistingDirectory(self, tr("Папка для экспорта"), str(preferred))
        if not selected:
            return
        destination = unique_folder(Path(selected), "node-matte")
        graph, bounds, renderer = self.node_editor.graph, self.project.tracking_range, self._node_job_renderer()

        def finish(path):
            self.recent_export = path
            self._message(Message("Экспорт готов · {0} · {1}", "PNG 16", path))
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

        self._start("Экспорт PNG по диапазону", lambda progress, cancel: renderer.export_png(
            graph, ident, bounds, destination, progress=progress, cancel=cancel), finish)

    def _track_panel(self, layout: QVBoxLayout) -> None:
        self.solve_profile = combo((("Полный расчёт", "full"), ("Быстрое превью", "preview")))
        self.solve_profile.setAccessibleName("Режим расчёта камеры")
        self.solve_profile.setToolTip("Выберите режим для расчёта или просмотра сохранённого результата.")
        self.solve_profile.currentIndexChanged.connect(self._profile_changed)
        layout.addWidget(self.solve_profile)
        self.quality_label = label("", "section")
        layout.addWidget(self.quality_label)
        self.quality_levels = (*PREVIEW_LEVELS, "full")
        self.quality_slider = QSlider(Qt.Orientation.Horizontal)
        self.quality_slider.setRange(0, len(self.quality_levels) - 1)
        self.quality_slider.setValue(self.quality_slider.maximum())
        self.quality_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.quality_slider.setTickInterval(1)
        self.quality_slider.setPageStep(1)
        self.quality_slider.setTracking(False)
        self.quality_slider.setAccessibleName("Скорость и детализация расчёта")
        self.quality_slider.setToolTip("Слева — самое быстрое превью, справа — полный расчёт в исходном разрешении.")
        self.quality_slider.valueChanged.connect(self._quality_changed)
        layout.addWidget(self.quality_slider)
        self.coverage = label("Решение камеры", "metric")
        layout.addWidget(self.coverage)
        self.metrics = label("Импортируйте один непрерывный шот.", "muted", wrap=True)
        layout.addWidget(self.metrics)
        self.pending = label("", "warning", wrap=True)
        self.pending.hide()
        layout.addWidget(self.pending)
        self.range_label = label("Диапазон трекинга", "section")
        layout.addWidget(self.range_label)
        bounds = QHBoxLayout()
        self.range_start, self.range_end = QSpinBox(), QSpinBox()
        for control, title, accessible in (
            (self.range_start, "С", "Первый кадр трекинга"),
            (self.range_end, "по", "Последний кадр трекинга включительно"),
        ):
            control.setKeyboardTracking(False)
            control.setRange(1, 1)
            control.setToolTip(accessible)
            control.setAccessibleName(accessible)
            bounds.addWidget(label(title, "muted"))
            bounds.addWidget(control, 1)
        self.range_start.valueChanged.connect(lambda value: self._edit_bound(True, value))
        self.range_end.valueChanged.connect(lambda value: self._edit_bound(False, value))
        layout.addLayout(bounds)
        shortcuts = QHBoxLayout()
        self.mark_in = button("С текущего", lambda: self.range_start.setValue(self.slider.value() + 1))
        self.mark_out = button("По текущий", lambda: self.range_end.setValue(self.slider.value() + 1))
        self.full_range = button("Весь шот", lambda: self._choose_range(0, len(self.project.frames) - 1))
        for control in (self.mark_in, self.mark_out, self.full_range):
            shortcuts.addWidget(control)
        layout.addLayout(shortcuts)
        form = QFormLayout()
        self.import_rate = combo(FPS_CHOICES)
        form.addRow("FPS импорта", self.import_rate)
        self.camera_model = combo(tuple((model, model) for model in CAMERA_MODELS))
        self.camera_model.setToolTip("SIMPLE_RADIAL подходит для большинства шотов с постоянным фокусом.")
        form.addRow("Модель объектива", self.camera_model)
        self.focal = QDoubleSpinBox()
        self.focal.setRange(0, 100000)
        self.focal.setDecimals(2)
        self.focal.setSpecialValueText("Авто")
        self.focal.setSuffix(" px")
        self.focal.setToolTip("Заданное значение фиксируется при расчёте.")
        form.addRow("Фокус", self.focal)
        self.feature_size = combo((("1280 px", 1280), ("1920 px", 1920), ("Исходный размер", None)))
        self.feature_size.setCurrentIndex(self.feature_size.findData(None))
        self.feature_size.setToolTip("Максимальная сторона для поиска точек. Позы и ошибки остаются в исходных пикселях.")
        self.feature_setting = QStackedWidget()
        self.feature_setting.addWidget(self.feature_size)
        self.preview_feature_label = label("", "muted", wrap=True)
        self.feature_setting.addWidget(self.preview_feature_label)
        form.addRow("Поиск точек", self.feature_setting)
        layout.addLayout(form)
        self.use_gpu = checked("Ускорение NVIDIA CUDA")
        layout.addWidget(self.use_gpu)
        self.solve_button = button("Рассчитать камеру", self._solve, primary=True)
        layout.addWidget(self.solve_button)
        self.gap_button = button("Следующий пропуск", self._next_gap)
        self.peak_button = button("Кадр с наибольшей P95", self._largest_error)
        layout.addWidget(self.gap_button)
        layout.addWidget(self.peak_button)
        self.clear_mask_button = button("Очистить маску кадра", self._clear_mask)
        self.clear_exclusions_button = button("Сбросить исключения треков", self._clear_exclusions)
        for control in (self.clear_mask_button, self.clear_exclusions_button):
            layout.addWidget(control)

    def _export_panel(self, layout: QVBoxLayout) -> None:
        layout.addWidget(label("Камера и объектив", "metric"))
        layout.addWidget(label("JSON сохраняет позы, параметры объектива и покрытие кадров.", "muted", wrap=True))
        blender = find_blender()
        self.blender_fbx = checked("Анимированная камера · FBX", blender is not None)
        self.blender_native = checked("Сцена Blender · BLEND", blender is not None)
        self.after_effects = checked("Композиция After Effects · JSX", False)
        self.cinema4d = checked("Сцена Cinema 4D · C4D / Python", False)
        self.export_cloud = checked("Цветное облако точек · PLY", False)
        self.export_cubes = checked("Примитивы · геометрия и OBJ", True)
        self.geometry_source = combo(GEOMETRY_SOURCES)
        self.geometry_source.setAccessibleName("Источник геометрии")
        self.export_plate = checked("Кадры без дисторсии · PNG", True)
        self.export_stmaps = checked("Карты искажений · EXR STMap", True)
        self.export_depth = checked("Глубина по видео · Z-depth EXR", False)
        self.export_mattes = checked("Матте объектов · PNG 16 бит", False)
        self.depth_preview_button = button("Превью Z-depth", self._show_depth_preview)
        self.after_effects.setToolTip("Создаёт композицию с камерой, опорными точками и исправленным фоном.")
        self.after_effects.toggled.connect(self._ae_toggled)
        for control in (self.blender_fbx, self.blender_native, self.after_effects, self.cinema4d,
                        self.export_plate, self.export_stmaps, self.export_depth, self.depth_preview_button,
                        self.export_mattes, self.export_cubes, self.export_cloud,
                        label("Источник геометрии", "section"), self.geometry_source):
            layout.addWidget(control)
        self.export_cloud.toggled.connect(self._refresh)
        self.c4d_hint = label("Локальная Cinema 4D запишет camera.c4d. На другом компьютере откройте "
                              "import_cinema4d.py в Script Manager и нажмите Execute.",
                              "muted", wrap=True)
        self.cinema4d.toggled.connect(self.c4d_hint.setVisible)
        layout.addWidget(self.c4d_hint)
        self.ae_hint = label("В After Effects запустите camera.jsx через File → Scripts → Run Script File…",
                             "muted", wrap=True)
        layout.addWidget(self.ae_hint)
        self.fusion_hint = label(
            "В импорте FBX в Fusion задайте Resampling Rate по FPS шота.", "muted", wrap=True,
        )
        layout.addWidget(self.fusion_hint)
        self.blender_fbx.toggled.connect(self.fusion_hint.setVisible)
        self.export_note = label("", "warning", wrap=True)
        layout.addWidget(self.export_note)
        self.export_button = self._with_icon(button("Экспортировать", self._export, primary=True), "export", primary=True)
        self.open_export_button = self._with_icon(button("Открыть папку экспорта", self._open_export), "folder")
        layout.addWidget(self.export_button)
        layout.addWidget(self.open_export_button)

    def _show_depth_preview(self):
        project = self.project
        if not project or not project.frames or self.threads:
            return
        index = self.slider.value()
        first, last = project.tracking_range
        if not first <= index <= last:
            first, last = 0, len(project.frames) - 1
        start = max(first, min(index - PREVIEW_FRAMES // 3, last - PREVIEW_FRAMES + 1))
        stop = min(last, start + PREVIEW_FRAMES - 1)
        frames = [self._solved_frame(f["plate_index"]) or f for f in project._frames_in_range(start, stop)]
        cameras = (self.solution or {}).get("cameras", {})
        selected = frames[index - start]
        camera = cameras.get(str(selected.get("camera_id")))
        if camera is None and len(cameras) == 1:
            camera = next(iter(cameras.values()))
        points = (self.solution or {}).get("points", ())
        meter_scale = self.alignment.scale if self.alignment and self.alignment.unit else None

        def finish(result):
            png, near, far, units = result
            dialog = QDialog(self)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dialog.setWindowTitle(tr("Z-depth · кадр {0}", index + 1))
            layout = QVBoxLayout(dialog)
            picture = QLabel()
            image = QPixmap()
            image.loadFromData(png, "PNG")
            picture.setPixmap(image.scaled(900, 560, Qt.AspectRatioMode.KeepAspectRatio,
                                          Qt.TransformationMode.SmoothTransformation))
            layout.addWidget(picture)
            units = tr({"meters": "м (оценка)", "tracking_units": "единицы трекинга",
                        "relative": "относительная глубина"}[units])
            layout.addWidget(label(tr("{0} · диапазон превью {1:.3g}–{2:.3g} · {3}",
                                      DEPTH_MODEL, near, far, units), "muted", wrap=True))
            dialog.open()

        self._start("Превью Z-depth", lambda progress, cancel: depth_preview(
            project.frames_dir, frames, index - start, camera, project.image_size, fps=project.fps,
            points=points, meter_scale=meter_scale, progress=progress, cancel=cancel), finish)

    def _splat_panel(self, layout: QVBoxLayout) -> None:
        layout.addWidget(label("Реконструкция сцены", "metric"))
        form = QFormLayout()
        self.splat_engine = combo(splats.SPLAT_ENGINES)
        form.addRow("Движок сплатов", self.splat_engine)
        self.splat_preset = combo(splats.RECONSTRUCTION_MODES)
        form.addRow("Режим реконструкции", self.splat_preset)
        self.splat_steps = QSpinBox()
        self.splat_steps.setRange(20, 30000)
        self.splat_steps.setValue(1500)
        self.splat_steps.setSingleStep(100)
        form.addRow("Шаги обучения", self.splat_steps)
        self.splat_limit = QSpinBox()
        self.splat_limit.setRange(1000, 1000000)
        self.splat_limit.setValue(150000)
        self.splat_limit.setSingleStep(10000)
        form.addRow("Лимит гауссиан", self.splat_limit)
        self.splat_pixel_limit = combo(splats.TRAINING_SIZES)
        self.splat_pixel_limit.setCurrentIndex(1)
        form.addRow("Размер обучения", self.splat_pixel_limit)
        self.splat_frame_limit = QSpinBox()
        self.splat_frame_limit.setRange(4, 1000)
        self.splat_frame_limit.setValue(100)
        self.splat_frame_limit.setSingleStep(10)
        form.addRow("Лимит кадров обучения", self.splat_frame_limit)

        def show_training_settings():
            custom = self.splat_preset.currentData() == "custom"
            for field in (self.splat_steps, self.splat_limit, self.splat_pixel_limit, self.splat_frame_limit):
                form.setRowVisible(field, custom)

        self.splat_preset.currentIndexChanged.connect(show_training_settings)
        layout.addLayout(form)
        self.splat_train = button("Построить сплат-сцену", self._train_splats, primary=True)
        self.splat_preview = button("Открыть 3D-просмотр", self._preview_splats)
        self.splat_refine = button("Уточнить позы по сплатам", self._refine)
        self.splat_revert = button("Вернуть позы до уточнения", self._revert_refinement)
        for control in (self.splat_train, self.splat_preview, self.splat_refine, self.splat_revert):
            layout.addWidget(control)
        self.splat_summary = label("", "muted", wrap=True)
        layout.addWidget(self.splat_summary)

    def _choose_output_root(self) -> None:
        if self.threads:
            return
        chosen = QFileDialog.getExistingDirectory(self, tr("Папка для новых проектов"), str(self.projects.parent),
                                                  QFileDialog.Option.ShowDirsOnly)
        if chosen:
            self.projects = Path(chosen).resolve()
            self._message(Message("Папка для новых проектов · {0}", self.projects))

    def _new_project(self) -> None:
        if self.threads:
            return
        dialog = NewProjectDialog(self, self.projects, before_create=self._confirm_project_switch)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.open_project(dialog.project, confirm=False)

    def _import(self) -> None:
        if self.threads:
            return
        ffmpeg, ffprobe = find_ffmpeg(), find_ffprobe()
        if not (ffmpeg and ffprobe):
            self._problem(Message("FFmpeg и ffprobe не найдены. Запустите Setup.ps1 из папки приложения."))
            return
        selected, _ = QFileDialog.getOpenFileName(
            self, tr("Открыть видео"), "", tr("Видео (*.mov *.mp4 *.mkv *.avi *.mxf *.webm *.m4v);;Все файлы (*.*)"),
        )
        if selected:
            empty = self.project if self.project is not None and not self.project.frames else None
            if empty is not None or self._confirm_project_switch():
                self._start_video_import(Path(selected), ffmpeg, ffprobe, empty)

    def _import_dropped(self, source):
        if self.threads:
            return
        ffmpeg, ffprobe = find_ffmpeg(), find_ffprobe()
        if not (ffmpeg and ffprobe):
            self._problem(Message("FFmpeg и ffprobe не найдены. Запустите Setup.ps1 из папки приложения."))
            return
        self._pause_play()
        dialog = NewProjectDialog(self, self.projects, video=source, before_create=self._confirm_project_switch)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._start_video_import(source, ffmpeg, ffprobe, dialog.project)

    def _start_video_import(self, source, ffmpeg, ffprobe, into):
        rate = self.import_rate.currentData()
        self._start(
            "Импорт видео",
            lambda progress, cancel: import_video(
                source, self.projects, ffmpeg=ffmpeg, ffprobe=ffprobe, requested_fps=rate,
                progress=progress, cancel=cancel, into=into),
            lambda project: self.open_project(project, confirm=False),
        )

    def _open(self) -> None:
        if self.threads:
            return
        selected, _ = QFileDialog.getOpenFileName(
            self, tr("Открыть проект"), str(self.projects), tr("Проект AR:S_Track (project.json);;JSON (*.json)"),
        )
        if selected:
            try:
                project = ShotProject.open(Path(selected))
                if self.project is None or self.project.directory != project.directory:
                    self.open_project(project)
            except (OSError, ValueError, KeyError) as exc:
                self._problem(error_text(exc))

    def _open_ply(self) -> None:
        if self.threads:
            return
        selected, _ = QFileDialog.getOpenFileName(
            self, tr("Открыть сплат-сцену"), "", tr("Гауссовы сплаты (*.ply)"),
        )
        if selected:
            path = Path(selected).resolve()
            if path == self.external_scene:
                self.scene_view.set_scene(None, None)
            self.external_scene = path
            self.scene_view.set_scene(None, path)
            self.view_tabs.setCurrentIndex(1)
            self._refresh()
            self._message(Message("Открыта сплат-сцена · {0}", self.external_scene))

    def _save_project(self) -> bool:
        if not self.project or self.threads:
            return False
        focus = QApplication.focusWidget()
        if isinstance(focus, (QSpinBox, QDoubleSpinBox)):
            focus.interpretText()
        state = {
            "profile": self.solve_profile.currentData(), "quality": self.preview_quality,
            "frame": self._displayed_index if self._displayed_index is not None else self.slider.value(),
            "view": ("shot", "scene", "split")[self.view_tabs.currentIndex()],
            "follow": self.scene_view.follow_button.isChecked(),
            "scene_mode": self.scene_view.mode_combo.currentData(), "controls": self._control_values(),
        }
        if self.node_editor.active:
            state["tool"] = "nodes"
            state["frame"] = self.slider.value()
        state.update(self.node_editor.workspace_values())
        if self._playback_range is not None:
            state["playback_range"] = list(self._playback_range)
        try:
            self.project.save(workspace=state)
        except (OSError, ValueError) as exc:
            self._problem(error_text(exc))
            return False
        self._message(Message("Проект сохранён · {0}", self.project.directory / "project.json"))
        return True

    def _confirm_project_save(self, title: str, stop_question: str = "") -> QMessageBox.StandardButton:
        buttons = QMessageBox.StandardButton
        if self.project is None and not self.threads:
            return buttons.Discard
        self._close_dialog_open = True
        try:
            if self.project is None:
                answer = QMessageBox.question(self, tr(title), tr(stop_question),
                                              buttons.Yes | buttons.No, buttons.No)
                return buttons.Discard if answer == buttons.Yes else buttons.Cancel
            dialog = QMessageBox(self)
            dialog.setOption(QMessageBox.Option.DontUseNativeDialog)
            dialog.setIcon(QMessageBox.Icon.Question)
            dialog.setWindowTitle(tr(title))
            dialog.setTextFormat(Qt.TextFormat.PlainText)
            name = self.project.data.get("title") or self.project.directory.name
            dialog.setText(tr("Сохранить рабочую область проекта «{0}» перед закрытием?", name))
            details = tr("Рабочая область включает текущий кадр, диапазон воспроизведения и вид вьюпортов. "
                         "Граф, маски и результаты сохраняются по мере работы.")
            if self.threads:
                details = tr("Перед закрытием текущая операция будет остановлена.") + "\n\n" + details
            dialog.setInformativeText(details)
            roles = QMessageBox.ButtonRole
            save = dialog.addButton(tr("Сохранить"), roles.AcceptRole)
            discard = dialog.addButton(tr("Закрыть без сохранения рабочей области"), roles.DestructiveRole)
            cancel = dialog.addButton(tr("Отмена"), roles.RejectRole)
            dialog.setDefaultButton(save)
            dialog.setEscapeButton(cancel)
            dialog.exec()
            answer = {save: buttons.Save, discard: buttons.Discard}.get(dialog.clickedButton(), buttons.Cancel)
            dialog.deleteLater()
            return answer
        finally:
            self._close_dialog_open = False

    def _save_if_requested(self, choice: QMessageBox.StandardButton) -> bool:
        return (choice == QMessageBox.StandardButton.Discard or
                choice == QMessageBox.StandardButton.Save and self._save_project())

    def _confirm_project_switch(self) -> bool:
        if self.threads or self._pending_close or self._close_dialog_open:
            return False
        if self._save_if_requested(self._confirm_project_save("Закрыть проект")):
            return True
        self._resume_after_close_attempt()
        return False

    def _prepare_close(self, target: str) -> bool:
        if self._close_dialog_open:
            return False
        if self._pending_close:
            pending_target, choice = self._pending_close
            if pending_target == "window" and target == "project":
                return False
            if self.threads:
                self._pending_close = target, choice
                return False
            self._pending_close = None
        elif target == "project":
            choice = self._confirm_project_save("Закрыть проект", "Остановить текущую операцию и закрыть проект?")
        else:
            choice = self._confirm_project_save("Закрыть приложение", "Остановить текущую операцию и закрыть окно?")
        if self.threads and choice != QMessageBox.StandardButton.Cancel:
            self._pending_close = target, choice
            self._cancel()
            self._refresh()
            return False
        deferred, self._deferred_job_success = self._deferred_job_success, None
        if self._save_if_requested(choice):
            return True
        if deferred is not None:
            self._deliver_job_success(*deferred)
        self._resume_after_close_attempt()
        return False

    def _resume_after_close_attempt(self):
        self._refresh()

    def _close_project(self) -> None:
        if self._prepare_close("project"):
            self._reset_project(save_inline_workspace=False)

    def _refresh_history_actions(self):
        enabled = self.project is not None and self.threads is None
        self.undo_action.setEnabled(enabled and bool(self._undo))
        self.redo_action.setEnabled(enabled and bool(self._redo))

    def _clear_history(self):
        self._undo.clear()
        self._redo.clear()
        self._refresh_history_actions()

    def _reset_project(self, *, save_inline_workspace=True) -> None:
        self._pause_play()
        self._clear_live()
        self._clear_history()
        self.play_start, self.play_first = 0., 0
        self._playback_range = None
        self.project = self.external_scene = self.recent_export = None
        self.node_editor.set_project(None)
        self._cancel_point_placement()
        self.user_tracks, self.selected_user_track = {}, None
        self.point_panel.update_tracks(self.user_tracks, None)
        self.object_mattes = []
        self.matte_adjustments = {}
        self._clear_matte_reads()
        self._matte_processor_key = self._matte_processor = None
        self.matte_draft = self._matte_overlay_key = None
        self.matte_panel.set_objects([], None)
        self.matte_panel.pick.setChecked(False)
        self.matte_panel.refine.setChecked(False)
        self._plate_retry.stop()
        self._split_frames.reset()
        self.image_cache.clear()
        self._displayed_index = None
        self.scene_view.set_scene(None, None)
        self.scene_view.set_shot_frame(None, None)
        self.scene_view.follow_button.setChecked(False)
        self._activate_result(None)
        self.plate.set_content(QImage(), None, None, None, set(), (1, 1))
        self.plate.hand.setChecked(False)
        self.plate.reset_navigation()
        self.plate.cursor_location = None
        self.plate.grid_center, self.plate.grid_radius = np.zeros(3), 1.
        self.timeline.set_frames([])
        self.timeline.set_tracking_range(None)
        self.timeline.set_selected(0)
        with QSignalBlocker(self.slider), QSignalBlocker(self.range_start), QSignalBlocker(self.range_end):
            self.slider.setRange(0, 0)
            self.range_start.setRange(1, 1)
            self.range_end.setRange(1, 1)
        self.view_tabs.setCurrentIndex(0)
        self.tabs.setCurrentIndex(0)
        self.preview_quality = DEFAULT_QUALITY
        self.solve_profile.setCurrentIndex(0)
        self._sync_quality_slider()
        self.point_size.setValue(5)
        self.point_shape.setCurrentIndex(0)
        self.cube_panel.shape.setCurrentIndex(0)
        self.import_rate.setCurrentIndex(0)
        self._restore_controls(self._control_defaults)
        self.log_entries.clear()
        self.log.clear()
        self.log_button.setChecked(False)
        self._toggle_log(False)
        self.last_message = None
        self.status.setText(tr("Готов к импорту"))
        self.status.setToolTip("")
        self._refresh()

    def _reset_project_results(self) -> None:
        project = self.project
        if project is None or self.threads:
            return
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self, tr("Очистить кэш и результаты…"),
            tr("Проект будет сброшен до загруженного футажа. Будут удалены граф, маски, ручные правки и результаты "
               "расчётов. Исходное видео, декодированные кадры и экспортированные файлы сохранятся."),
            buttons.Yes | buttons.Cancel, buttons.Cancel,
        )
        if answer != buttons.Yes:
            return
        pending = (*self._split_frames.pending.values(), *self.node_editor.preview_futures())
        self._reset_project(save_inline_workspace=False)

        def work(progress, cancel):
            try:
                while unfinished := tuple(future for future in pending if not future.done()):
                    check_cancel(cancel)
                    wait(unfinished, timeout=.25)
                fresh, remaining = reset_project_to_footage(project, progress=progress, cancel=cancel)
                return fresh, remaining, None, ""
            except InterruptedError as error:
                return project, None, error, ""
            except Exception as error:
                return project, None, error, traceback.format_exc()

        def finish(result):
            fresh, remaining, error, trace = result
            self.open_project(fresh, confirm=False)
            if error is not None:
                self._failed(error_text(error), trace)
                return
            self._message(Message("Проект сброшен до загруженного футажа."))
            if remaining is not None:
                self._problem(Message("Не удалось удалить часть временных файлов. Папка · {0}", remaining))

        self._start("Очистка проекта", work, finish)

    def open_project(self, project: ShotProject, *, confirm=True) -> bool:
        state = project.data.get("workspace")
        state = state if isinstance(state, dict) else {}
        profile = state.get("profile")
        preview = (profile == "preview" if profile in ("full", "preview")
                   else not project.solution_path().is_file() and project.solution_path(True).is_file())
        solution = project.load_solution(preview=preview) if project.frames else None
        objects = load_mattes(project)
        matte_adjustments = load_edits(matte_root(project))
        reopening = self.project is not None and self.project.directory == project.directory
        if confirm and not reopening and not self._confirm_project_switch():
            return False
        if self.project is not None or self.external_scene is not None:
            self._reset_project(save_inline_workspace=reopening)
        self.project = project
        bounds = state.get("playback_range")
        if (isinstance(bounds, list) and len(bounds) == 2 and all(type(index) is int for index in bounds)
                and 0 <= bounds[0] <= bounds[1] < len(project.frames)):
            self._playback_range = bounds[0], bounds[1]
        self.node_editor.set_project(project, state)
        self.object_mattes = objects
        self.matte_adjustments = matte_adjustments
        self.matte_panel.set_objects(objects, None)
        self.user_tracks = load_point_tracks(project.data.get("point_tracks"), len(project.frames), project.image_size)
        self.selected_user_track = next(iter(self.user_tracks), None)
        self.point_panel.update_tracks(self.user_tracks, self.selected_user_track)
        self._displayed_index = None
        self._split_frames.reset()
        self._plate_retry.stop()
        self.image_cache.clear()
        saved_quality = (project.data.get("preview", {}).get("solve_options") or {}).get("preview_quality", DEFAULT_QUALITY)
        preferred = state.get("quality", saved_quality)
        self.preview_quality = preferred if isinstance(preferred, str) and preferred in PREVIEW_LEVELS else DEFAULT_QUALITY
        with QSignalBlocker(self.solve_profile):
            self.solve_profile.setCurrentIndex(self.solve_profile.findData("preview" if preview else "full"))
        self._sync_quality_slider()
        first, last = project.tracking_range
        frame = state.get("frame", first)
        frame = frame if type(frame) is int and 0 <= frame < len(project.frames) else first
        with QSignalBlocker(self.slider), QSignalBlocker(self.range_start), QSignalBlocker(self.range_end):
            count = len(project.frames)
            self.slider.setRange(0, max(0, count - 1))
            self.slider.setValue(frame)
            self.range_start.setRange(1, max(1, count - 1))
            self.range_end.setRange(2 if count else 1, max(1, count))
            self.range_start.setValue(first + 1)
            self.range_end.setValue(last + 1)
        self.view_tabs.setCurrentIndex(0)
        self._show_point_style(project.data.get("point_style"))
        self._activate_result(solution)
        saved = self.result_state.get("solve_options", {})
        self.camera_model.setCurrentIndex(max(0, self.camera_model.findData(saved.get("camera_model"))))
        self.focal.setValue(saved.get("focal_px") or 0)
        self.use_gpu.setChecked(saved.get("use_gpu", True))
        full_options = project.data.get("solve_options", {})
        self.feature_size.setCurrentIndex(max(0, self.feature_size.findData(full_options.get("feature_max_size"))))
        self._restore_controls(state.get("controls"))
        view = state.get("view", "shot")
        self.view_tabs.setCurrentIndex(("shot", "scene", "split").index(view) if view in ("shot", "scene", "split") else 0)
        if type(state.get("follow")) is bool:
            self.scene_view.follow_button.setChecked(state["follow"])
        if state.get("scene_mode") in ("points", "splats"):
            self.scene_view.set_mode(state["scene_mode"])
        if state.get("tool") == "nodes":
            self.tabs.setCurrentWidget(self.nodes_tab)
        self._message(Message("Проект · {0}", project.directory))
        return True

    @property
    def preview_mode(self) -> bool:
        return self.solve_profile.currentData() == "preview"

    def _profile_changed(self) -> None:
        self._sync_quality_slider()
        if self.project and not self.threads:
            try:
                solution = self.project.load_solution(preview=self.preview_mode)
            except (OSError, ValueError, KeyError) as exc:
                self._activate_result(None)
                self._problem(error_text(exc))
                return
            self._activate_result(solution)

    def _sync_quality_slider(self):
        key = self.preview_quality if self.preview_mode else "full"
        with QSignalBlocker(self.quality_slider):
            self.quality_slider.setValue(self.quality_levels.index(key))

    def _quality_changed(self, index):
        key = self.quality_levels[index]
        if key == "full":
            self.feature_size.setCurrentIndex(self.feature_size.findData(None))
        else:
            self.preview_quality = key
        self.solve_profile.setCurrentIndex(self.solve_profile.findData("full" if key == "full" else "preview"))
        self._refresh()

    def _activate_result(self, solution) -> None:
        self._pause_play()
        self.mode.setCurrentIndex(0)
        state = self.result_state
        if solution and solution.get("solve_token") != state.get("solve_token"):
            state.pop("scene_alignment", None)
            state.pop("anchors", None)
            state.update(solve_token=solution.get("solve_token"), ignored_tracks=[], test_cubes=[], splats=None)
        self.recent_export = None
        remembered = state.get("last_export")
        if remembered and (self.project.directory / remembered).is_dir():
            self.recent_export = self.project.directory / remembered
        self._set_solution(fill_camera_gaps(solution) if solution is not None else None)

    def _set_solution(self, solution: dict | None) -> None:
        self.solution = solution
        self.points = {point["id"]: point for point in solution.get("points", [])} if solution else {}
        self._update_spatial_points()
        self.cubes = load_cubes(self.result_state, self.points) if solution else []
        self._cube_drag = self.selected_cube = None
        self.cube_panel.pick.setChecked(False)
        if self.points:
            sample = np.array([p["xyz"] for p in list(self.points.values())[::max(1, len(self.points) // 1024)]])
            low, high = np.percentile(sample, (3, 97), axis=0)
            self.plate.grid_center, self.plate.grid_radius = (low + high) / 2, max(1e-4, np.linalg.norm(high - low) / 2)
        self._load_alignment()
        if self.project:
            self.external_scene = None
            frames = self.project.frames.copy()
            if solution:
                first, last = solution["tracking_range"]
                frames[first:last + 1] = solution["frames"]
            self.timeline.set_frames(frames)
            self.timeline.set_tracking_range(self.project.tracking_range if frames else None)
            self._set_project_scene()
        self._refresh()
        self._show_frame(self.slider.value())

    def _set_project_scene(self):
        self.scene_view.set_scene(self.solution, self.project.load_splat_path(preview=self.preview_mode))

    def _range_matches_solution(self) -> bool:
        return bool(self.project and self.solution and
                    self.project.tracking_range == tuple(self.solution["tracking_range"]))

    def _edit_bound(self, start: bool, value: int) -> None:
        if self.threads or not self.project:
            return
        first, last = self.project.tracking_range
        index = value - 1
        if start:
            self._choose_range(index, max(last, index + 1))
        else:
            self._choose_range(min(first, index - 1), index)

    def _choose_range(self, first: int, last: int) -> bool:
        if self.threads or not self.project or not self.project.frames:
            return False
        previous = self.project.tracking_range
        try:
            self.project.set_tracking_range(first, last)
        except (OSError, ValueError) as exc:
            self._problem(error_text(exc))
        first, last = self.project.tracking_range
        if (first, last) != previous:
            self._pause_play()
        with QSignalBlocker(self.range_start), QSignalBlocker(self.range_end):
            self.range_start.setValue(first + 1)
            self.range_end.setValue(last + 1)
        self.timeline.set_tracking_range((first, last))
        self._refresh()
        self._show_frame(self.slider.value())
        current = (first, last)
        if current != previous:
            self._record_edit(lambda: self._choose_range(*previous), lambda: self._choose_range(*current))
        return current != previous

    def _view_changed(self, index: int) -> None:
        split = index == 2
        self.scene_view.set_compact_controls(split)
        self.plate_panel.setProperty("split", split)
        self.plate_panel.style().unpolish(self.plate_panel)
        self.plate_panel.style().polish(self.plate_panel)
        inset = 0 if split else 1
        self.plate_panel.layout().setContentsMargins(inset, inset, inset, inset)
        self._plate_retry.stop()
        if not split:
            self._split_frames.reset()
            self._split_warming = False
        for content, single, shared in ((self.plate_panel, self.single_plate, self.split_view.shot_pane),
                                        (self.scene_view, self.single_scene, self.split_scene)):
            host = shared if split else single
            if content.parentWidget() is not host:
                host.layout().addWidget(content)
                content.show()
        if index != 1 and self.external_scene and self.project:
            self.external_scene = None
            self._set_project_scene()
        if split and self.project:
            self.scene_view.follow_button.setChecked(True)
        if index == 1:
            self._leave_reference_pick()
            self._cancel_point_placement()
            if self.external_scene:
                self._pause_play()
            self.mode.setCurrentIndex(0)
        self.plate_tools.setVisible(index != 1)
        self._refresh_chrome_icons()
        self.playback_panel.setVisible(index != 1 or (self.project is not None and not self.external_scene))
        self.split_view.set_comparison(split, self.plate)
        self._update_synced_plate()
        self._refresh()
        self._marker_controls_visibility()

    def _marker_controls_visibility(self) -> None:
        show = self.view_tabs.currentIndex() != 1 or self.scene_view.mode_combo.currentData() == "points"
        self.marker_controls.setVisible(show)

    def _apply_point_style(self) -> None:
        size, shape = self.point_size.value(), self.point_shape.currentData()
        self.plate.set_point_style(size, shape)
        self.scene_view.set_point_style(size, shape)

    def _point_style_changed(self) -> None:
        if not self.project:
            self._apply_point_style()
            return
        previous = self.project.data.get("point_style")
        style = {"shape": self.point_shape.currentData(), "size_px": self.point_size.value()}
        if style != previous:
            try:
                self._restore_point_style(style)
            except OSError as exc:
                self._show_point_style(previous)
                self._problem(error_text(exc))
                return
            self._record_edit(lambda: self._restore_point_style(previous), lambda: self._restore_point_style(style))

    def _restore_point_style(self, style):
        self.project._update_scene_settings({"point_style": style} if style else {},
                                            () if style else ("point_style",), False)
        self._show_point_style(style)
        return True

    def _show_point_style(self, style):
        style = style or {}
        with QSignalBlocker(self.point_shape), QSignalBlocker(self.point_size):
            self.point_shape.setCurrentIndex(max(0, self.point_shape.findData(style.get("shape", "circle"))))
            self.point_size.setValue(style.get("size_px", 5))
        self._apply_point_style()

    def _ae_toggled(self, enabled: bool) -> None:
        if enabled:
            self.export_plate.setChecked(True)
        self._refresh()

    def _split_plate_resized(self):
        if self.project and self.view_tabs.currentIndex() == 2:
            self._plate_retry.start(80)

    def _preview_zoom_changed(self):
        if self.project and self.project.frames and self.view_tabs.currentIndex() == 2:
            self._plate_retry.start(60)
        if not self.plate.image.isNull() and self.tabs.currentWidget() is self.matte_tab:
            self._refresh_matte()

    def _prepare_next_pose(self, index):
        if not self.play_direction or self.view_tabs.currentIndex() != 2 or not self.solution:
            return
        first, last = self._playback_bounds()
        if not self._split_warming:
            elapsed = int((time.monotonic() - self.play_start) * float(Fraction(self.project.fps)))
            due = self.play_first + self.play_direction * elapsed
            if self.loop_button.isChecked():
                due = first + (due - first) % (last - first + 1)
            if due != index:
                # The transport already owes a new pair. Give that actual request
                # the next GPU slot instead of speculating on a frame it may skip.
                return
        target = index + self.play_direction
        if self.loop_button.isChecked():
            target = first + (target - first) % (last - first + 1)
        if first <= target <= last:
            frame = self._solved_frame(target)
            if frame and frame.get("world_from_camera") is not None:
                camera = self.solution["cameras"].get(str(frame["camera_id"]))
                if camera:
                    self.scene_view.prepare_next_shot(frame, camera)

    @Slot(int)
    def _show_frame(self, index: int) -> None:
        if not self.project or not self.project.frames:
            return
        if self.node_editor.active:
            self.node_editor.set_frame(index, playing=bool(self.play_direction), direction=self.play_direction,
                                       loop=self.loop_button.isChecked(), scrubbing=self.slider.isSliderDown(),
                                       playback_bounds=self._playback_bounds())
            self.mark_in.setEnabled(not self.threads and index < len(self.project.frames) - 1)
            self.mark_out.setEnabled(not self.threads and index > 0)
            return
        self._show_shot_frame(index)

    def _update_synced_plate(self, *_args) -> None:
        if self.project and self.project.frames:
            self._show_frame(self.slider.value())

    def _show_synced_plate(self, index: int) -> None:
        if self.node_editor.active:
            return
        if self.project and (index < 0 or (self.slider.value() == index and self._displayed_index != index)):
            self._update_synced_plate()
        if index >= 0 and self.timer.isActive():
            QTimer.singleShot(0, self._play_tick)

    def _display_plate(self, index: int, frame, camera, image=None) -> None:
        self._set_editable_plate(index, frame, camera, image)
        if self.tabs.currentWidget() is self.matte_tab:
            self._refresh_matte()
        if self.tabs.currentWidget() is self.point_tab:
            self._refresh_user_points()
        self.timeline.set_selected(index)
        self._frame_caption(index, frame)
        self.clear_mask_button.setEnabled(not self.threads and self.plate.mask is not None)
        self.mark_in.setEnabled(not self.threads and index < len(self.project.frames) - 1)
        self.mark_out.setEnabled(not self.threads and index > 0)
        self._prepare_next_pose(index)

    def _frame_caption(self, index: int, frame: dict | None) -> None:
        timecode = self.project.frames[index]["time_seconds"]
        self.frame_text.setText(tr("{0}/{1}  ·  {2:.3f} с", index + 1, len(self.project.frames), timecode))
        source = self.project.frames[index]
        if self.project.data.get("resampled") and source.get("source_frame") is not None:
            source_label = tr("Исходный кадр {0}", source["source_frame"] + 1)
            if source.get("source_time_seconds") is not None:
                source_label += tr(" · {0:.3f} с", source["source_time_seconds"])
            self.frame_text.setToolTip(source_label)
        else:
            self.frame_text.setToolTip(tr("Номер на таймлайне проекта и время от начала шота"))
        if frame is None:
            self.frame_quality.setText(tr("Кадр вне рассчитанного диапазона" if self.solution else "График P95 и пропусков"))
        elif frame["world_from_camera"] is None:
            self.frame_quality.setText(tr("Для этого кадра поза отсутствует"))
        elif frame.get("pose_source") == INTERPOLATED_POSE:
            self.frame_quality.setText(tr("Интерполированная поза"))
        else:
            source_label = {"colmap": "Опорный кадр · ", "optical_flow_pnp": "Оптический поток · "}.get(
                frame.get("pose_source"), "")
            self.frame_quality.setText(tr(
                "{0}Точек {1}   ·   Медиана {2}   ·   P95 {3}", tr(source_label), len(frame["observations"]),
                pixel(frame.get("median_error_px")), pixel(frame.get("p95_error_px")),
            ))

    def _refresh(self) -> None:
        project = self.project
        has_frames = bool(project and project.frames)
        busy = self.threads is not None
        idle = not busy
        self.plate.allow_import = idle
        self.plate.empty_import.setEnabled(idle)
        self.plate.empty_open.setEnabled(idle)
        self.plate.navigation.setEnabled(has_frames and self._live_previous_view is None)
        self.ready_icon.setVisible(idle)
        self._refresh_history_actions()
        self.save_action.setEnabled(idle and project is not None)
        self.reset_results_action.setEnabled(idle and project is not None)
        self.close_project_action.setEnabled(self._pending_close is None and
                                            (project is not None or self.external_scene is not None or busy))
        self._refresh_user_points()
        solved = self.solution is not None
        matching = self._range_matches_solution()
        preview = self.preview_mode
        self.scene_panel.setEnabled(idle and solved)
        self.cube_panel.setEnabled(idle and solved and not self.external_scene)
        if self._cubes_external != bool(self.external_scene):
            self._display_cubes()
        self.scene_view.set_alignment(None if self.external_scene else self.alignment)
        self.feature_setting.setCurrentIndex(int(preview))
        quality = PREVIEW_LEVELS[self.preview_quality]
        self.quality_label.setText(tr("Детализация · {0}", tr(quality.name if preview else "Полный расчёт")))
        self.preview_feature_label.setText(tr("Поиск до {0} px · опорных кадров/с ≈ {1} · до {2} признаков на кадр",
                                             quality.sift_size, quality.keyframes_per_second, quality.features))
        self.solve_button.setText(tr("Рассчитать превью" if preview else "Рассчитать камеру"))
        for control in (self.import_button, self.open_button, self.import_rate):
            control.setEnabled(idle)
        for control in (self.slider, self.back, self.forward, self.play, self.reverse_play, self.stop_button, self.loop_button):
            control.setEnabled(has_frames and self._live_previous_view is None)
        self.timeline.setEnabled(has_frames and self._live_previous_view is None)
        self.pause_button.setEnabled(self.timer.isActive())
        for control in (self.mode, self.camera_model, self.focal, self.feature_size, self.use_gpu,
                        self.solve_profile, self.quality_slider, self.solve_button, self.range_start, self.range_end):
            control.setEnabled(idle and has_frames)
        self.mark_in.setEnabled(idle and has_frames and self.slider.value() < self.slider.maximum())
        self.mark_out.setEnabled(idle and has_frames and self.slider.value() > 0)
        self.full_range.setEnabled(idle and has_frames and project.tracking_range != (0, len(project.frames) - 1))
        for control in (self.point_size, self.point_shape, self.marker_label):
            control.setEnabled(idle and solved)
        for control in (self.blender_fbx, self.blender_native, self.after_effects, self.cinema4d, self.export_stmaps,
                        self.export_cloud,
                        self.export_button, self.splat_train, self.splat_engine, self.splat_preset, self.splat_steps, self.splat_limit,
                        self.splat_pixel_limit, self.splat_frame_limit):
            control.setEnabled(idle and matching)
        self.export_plate.setEnabled(idle and matching)
        self.export_mattes.setEnabled(idle and matching and bool(self._ready_mattes()))
        self._refresh_matte()
        self.ae_hint.setVisible(self.after_effects.isChecked())
        self.c4d_hint.setVisible(self.cinema4d.isChecked())
        self.fusion_hint.setVisible(self.blender_fbx.isChecked())
        self.export_plate.setToolTip(tr("Исправленная последовательность служит фоном композиции After Effects.")
                                     if self.after_effects.isChecked() else "")
        self.mode.model().item(self.mode.findData("exclude")).setEnabled(solved)
        self.brush.setEnabled(idle and self.plate.mode in {"mask", "erase"})
        self.open_export_button.setEnabled(self.recent_export is not None)
        self.gap_button.setEnabled(solved and any(frame["world_from_camera"] is None for frame in self.solution["frames"]))
        self.peak_button.setEnabled(solved and any(frame.get("p95_error_px") is not None for frame in self.solution["frames"]))
        data = project.data if project else {}
        state = self.result_state
        self.clear_mask_button.setEnabled(idle and has_frames and self._displayed_index is not None
                                          and project.mask_path(self._displayed_index).is_file())
        self.clear_exclusions_button.setEnabled(idle and bool(state.get("ignored_tracks") or state.get("excluded_observations")))
        ply = project.load_splat_path(preview=preview) if project else None
        has_depth = video_depth_runtime() is not None
        self._refresh_nodes(has_depth)
        self.export_depth.setEnabled(idle and matching and has_depth)
        self.depth_preview_button.setEnabled(idle and has_frames and has_depth)
        self.export_depth.setToolTip(
            tr("Расчёт глубины по видео · {0}", DEPTH_MODEL) if has_depth else
            tr("Для глубины по видео запустите Setup-Passes.ps1 -Depth.")
        )
        self.depth_preview_button.setToolTip(self.export_depth.toolTip())
        self.geometry_source.model().item(1).setEnabled(ply is not None)
        if not ply and self.geometry_source.currentIndex() == 1:
            self.geometry_source.setCurrentIndex(0)
        self.geometry_source.setEnabled(idle and matching and self.export_cloud.isChecked())
        self.export_cubes.setEnabled(idle and matching and bool(self.cubes))
        self.splat_preview.setEnabled(ply is not None)
        self.splat_refine.setEnabled(idle and matching and ply is not None)
        self.splat_revert.setEnabled(idle and matching and bool(self.solution.get("splat_refinement")) and
                                     project.solution_path(preview, before_splats=True).is_file())
        if has_frames:
            width, height = project.image_size
            suffix = tr(" · CFR-привязка") if data.get("resampled") else ""
            if preview:
                suffix += tr(" · Превью")
            self.clip_name.setText(tr("{0}  ·  {1} × {2}  ·  {3:.3f} кадр/с{4}", data["title"],
                                      width, height, float(Fraction(project.fps)), suffix))
            first, last = project.tracking_range
            self.range_label.setText(tr("Диапазон трекинга · {0} кадр.", last - first + 1))
        else:
            self.clip_name.setText(tr("{0} · без видео", data["title"]) if project else tr("Проект не открыт"))
            self.range_label.setText(tr("Диапазон трекинга"))
            self.frame_text.setText("—")
            self.frame_text.setToolTip("")
            self.frame_quality.setText(tr("График P95 и пропусков"))
        if self.external_scene and self.view_tabs.currentIndex() == 1:
            self.clip_name.setText(self.external_scene.name)
        range_note = ""
        if solved and not matching:
            first, last = self.solution["tracking_range"]
            range_note = tr("Текущий расчёт — кадры {0}–{1}. Рассчитайте выбранный диапазон или верните "
                            "границы текущего расчёта.", first + 1, last + 1)
        notes = [range_note] if range_note else []
        if solved and state.get("solve_dirty"):
            notes.append(tr("После изменения масок или треков нужен пересчёт."))
        self.pending.setVisible(bool(notes))
        self.pending.setText(" ".join(notes))
        if solved:
            summary = self.solution["summary"]
            registered = summary["registered_frames"]
            total = summary["total_frames"]
            prefix = tr("Превью · ") if preview else ""
            coverage = tr("{0}{1}/{2} кадров решено", prefix, registered, total)
            if interpolated := summary.get("interpolated_frames", 0):
                coverage += "\n" + tr("Интерполировано кадров · {0}", interpolated)
            self.coverage.setText(coverage)
            methods = {"forward_motion": " · Продольное движение", "multiscale_colmap": " · Многошкальная инициализация"}
            method = tr(methods.get(summary.get("initialization"), ""))
            seconds = summary.get("elapsed_seconds")
            duration = tr(" · {0:.1f} с", seconds) if seconds is not None else ""
            sampled = (tr("\nОпорных кадров {0}/{1} · По потоку {2}", summary["registered_keyframes"],
                          summary["keyframes"], summary["flow_frames"]) if preview and "keyframes" in summary else "")
            if preview and sampled:
                saved_quality = PREVIEW_LEVELS.get(summary.get("preview_quality"), PREVIEW_LEVELS[DEFAULT_QUALITY])
                sampled += tr(" · {0}", tr(saved_quality.name))
            self.metrics.setText(tr("Медиана {0} · P95 {1}\nОпорных точек {2:,} · {3}{4}{5}{6}",
                                    pixel(summary.get("median_error_px")), pixel(summary.get("p95_error_px")),
                                    len(self.points), summary.get("backend", "").upper(), method, duration, sampled))
            warning = range_note
            if summary.get("posed_frames", registered) < total:
                warning += tr("\nВ диапазоне есть пропуски. Cinema 4D и After Effects получат камеру на каждом "
                              "решённом отрезке. Для FBX и BLEND требуется полное покрытие.")
            if not find_blender():
                warning += tr("\nДля FBX и BLEND требуется Blender.")
            self.export_note.setText((tr("Экспорт выбранного превью. ") if preview else "") + warning.strip())
        else:
            self.coverage.setText(tr("Превью камеры" if preview else "Решение камеры"))
            self.metrics.setText(tr("Импортируйте один непрерывный шот." if not has_frames else
                                    "3D по опорным кадрам, между ними — измерение по оптическому потоку."
                                    if preview else "Выберите модель объектива и запустите расчёт."))
            self.export_note.clear()
        splat_data = state.get("splats") if ply else None
        text = tr("{0:,} гауссиан · {1} шагов", splat_data["gaussians"], splat_data["steps"]) if splat_data else ""
        refinement = self.solution.get("splat_refinement") if solved else None
        if refinement:
            accepted = refinement.get("accepted_frames")
            if isinstance(accepted, list):
                accepted = len(accepted)
            if accepted is not None:
                evaluated = refinement.get("evaluated_frames")
                suffix = tr(" из {0}", evaluated) if isinstance(evaluated, int) else ""
                text += tr("\nПринято уточнений — {0}{1}", accepted, suffix)
        self.splat_summary.setText("\n".join(filter(None, (range_note, text.strip()))))

    def _set_loop(self, enabled: bool) -> None:
        if self.timer.isActive():
            self.play_first, self.play_start = self.slider.value(), time.monotonic()
        self.preferences.save("loop", enabled)

    def _seek(self, index: int) -> None:
        if self.play_direction:
            self._pause_play()
        self.slider.setValue(index)

    def _playback_bounds(self):
        return self._playback_range if self._playback_range is not None else self.project.tracking_range

    def _rewind_play(self) -> None:
        if self.project:
            self._seek(self._playback_bounds()[0])

    def _start_play(self, direction: int) -> None:
        if not self.project or not self.project.frames:
            return
        self._leave_reference_pick()
        self._cancel_point_placement()
        self.mode.setCurrentIndex(0)
        if self.play_direction and self.view_tabs.currentIndex() == 2:
            self._pause_play()
        first, last = self._playback_bounds()
        index = self.slider.value()
        if not first <= index <= last or index == (last if direction > 0 else first):
            self.slider.setValue(first if direction > 0 else last)
        self.play_direction = direction
        self.play_first, self.play_start = self.slider.value(), time.monotonic()
        self._preview_warm_until = 0.
        self._split_warming = not self.node_editor.active and self.view_tabs.currentIndex() == 2
        if self._split_warming:
            self._prime_split(self.play_first)
            self._prepare_next_pose(self.play_first)
        elif not self.node_editor.active:
            self._prime_split(self.play_first)
        elif hasattr(self.node_editor, "playback_ready"):
            self._preview_warm_until = self.play_start + .45
            self._show_frame(self.play_first)
        self._play_rate = float(Fraction(self.project.fps))
        self.play.setChecked(direction > 0)
        self.reverse_play.setChecked(direction < 0)
        self.pause_button.setEnabled(True)
        self.timer.start(max(1, min(16, round(500 / self._play_rate))))

    def _pause_play(self) -> None:
        playing = bool(self.play_direction)
        self.timer.stop()
        self.play_direction = 0
        self._preview_warm_until = 0.
        self._split_warming = False
        self.play.setChecked(False)
        self.reverse_play.setChecked(False)
        self.pause_button.setEnabled(False)
        if self.node_editor.active and playing:
            self._show_frame(self.slider.value())
        elif playing and self.project and self.view_tabs.currentIndex() == 2 and self._displayed_index is not None:
            # Freeze the pair actually on screen, even if the next pose or PNG is in flight.
            self.slider.setValue(self._displayed_index)

    def _play_tick(self) -> None:
        if not self.play_direction or not self.project:
            return
        if self._preview_warm_until:
            if time.monotonic() < self._preview_warm_until and not self.node_editor.playback_ready():
                return
            self._preview_warm_until = 0.
            self.play_start = time.monotonic()
        view = 0 if self.node_editor.active else self.view_tabs.currentIndex()
        if view == 2:
            wanted = self._prime_split(self.slider.value())
            if self._displayed_index != self.slider.value():
                return
            if self._split_warming:
                if any(self._split_frames.image(i) is None for i in wanted[1:4]):
                    return
                self._split_warming = False
                self.play_start = time.monotonic()
        if view != 0 and self.scene_view.waiting_for_shot():
            return
        if self.node_editor.active:
            waiting = getattr(self.node_editor, "waiting_for_scene_frame", None)
            if waiting is not None and waiting():
                return
        first, last = self._playback_bounds()
        fps = self._play_rate
        elapsed = int((time.monotonic() - self.play_start) * fps)
        index = self.play_first + self.play_direction * elapsed
        if self.loop_button.isChecked():
            index = first + (index - first) % (last - first + 1)
        elif (self.play_direction > 0 and index >= last) or (self.play_direction < 0 and index <= first):
            self._pause_play()
            index = min(last, max(first, index))
        if self.play_direction and self.node_editor.active and index == self.slider.value():
            # Prefetch only while the current frame still owns this playback interval.
            prepare = getattr(self.node_editor, "prepare_next_scene_frame", None)
            if prepare is not None:
                prepare()
        self.slider.setValue(index)
        if self.play_direction and view == 2:
            deadline = self.play_start + (elapsed + 1) / fps
            self.timer.start(max(1, math.ceil((deadline - time.monotonic()) * 1000)))

    def _solve(self) -> None:
        project = self.project
        if self.threads or not project or not project.frames:
            return
        colmap = find_colmap()
        if colmap is None:
            self._problem(Message("COLMAP не найден. Запустите Setup.ps1 из папки приложения."))
            return
        frames = project.tracking_frames()
        preview = self.preview_mode
        state = self.result_state
        options = {
            "use_gpu": self.use_gpu.isChecked(), "camera_model": self.camera_model.currentData(),
            "focal_px": self.focal.value() or None,
            "feature_max_size": PREVIEW_LEVELS[self.preview_quality].sift_size if preview else self.feature_size.currentData(),
        }
        if preview:
            options["preview_quality"] = self.preview_quality
        ignored = set(state.get("ignored_tracks", []))
        static_tracks = tuple(track for track in self.user_tracks.values() if track.static)
        exclusions = {name: list(points) for name, points in state.get("excluded_observations", {}).items()}
        if ignored and self.solution:
            for frame in self.solution["frames"]:
                coordinates = [[x, y] for point_id, x, y, _ in frame["observations"] if point_id in ignored]
                if coordinates:
                    exclusions.setdefault(frame["file_name"], []).extend(coordinates)

        def work(progress, cancel):
            solution = solve_shot(
                project.frames_dir, project.subdir("work"), frames, colmap=colmap,
                masks_dir=project.masks_dir if project.masks_dir.is_dir() else None,
                excluded_observations=exclusions, preview=preview, progress=progress, cancel=cancel,
                live=progress, **options,
            )
            if static_tracks:
                solution = refine_camera_with_tracks(solution, static_tracks, progress=progress, cancel=cancel)
            solution["footage"] = {
                key: project.data.get(key) for key in (
                    "source", "source_timecode", "source_sample_aspect_ratio", "resampled",
                )
            }
            solution["solve_token"] = uuid4().hex
            return solution

        def finish(solution):
            project.save_solution(solution)
            self._clear_history()
            state.pop("scene_alignment", None)
            state.pop("anchors", None)
            state.update(solve_token=solution["solve_token"], solve_options=options, ignored_tracks=[],
                         excluded_observations=exclusions, test_cubes=[], solve_dirty=False)
            project.solution_path(preview, before_splats=True).unlink(missing_ok=True)
            project.set_splats(None, preview=preview)
            first, last = project.tracking_range
            if not first <= self.slider.value() <= last:
                with QSignalBlocker(self.slider):
                    self.slider.setValue(first)
            self._set_solution(fill_camera_gaps(solution))
            summary = solution["summary"]
            self._message(Message("{0} · {1} из {2} кадров за {3:.1f} с", Message("Превью" if preview else "Камера"),
                                  summary["registered_frames"], summary["total_frames"], summary["elapsed_seconds"]))

        self._start("Расчёт превью" if preview else "Расчёт камеры", work, finish, live=True)

    def _export(self) -> None:
        if self.threads or not self._range_matches_solution():
            return
        preferred = self.project.subdir("exports")
        preferred.mkdir(parents=True, exist_ok=True)
        selected = QFileDialog.getExistingDirectory(self, tr("Папка для экспорта"), str(preferred),
                                                    QFileDialog.Option.ShowDirsOnly)
        if not selected:
            return
        destination = unique_folder(Path(selected), "camera-preview" if self.preview_mode else "camera")
        project = self.project
        solution = include_landmarks(self.solution, self.user_landmarks, self.spatial_observations)
        state = self.result_state
        options = {
            "fps": project.fps, "blender": find_blender(),
            "make_fbx": self.blender_fbx.isChecked(), "make_blend": self.blender_native.isChecked(),
            "make_c4d": self.cinema4d.isChecked(), "make_cloud": self.export_cloud.isChecked(),
            "cubes": export_cubes(self.cubes, self.alignment) if self.export_cubes.isChecked() else [],
            "geometry_splats": (project.load_splat_path(preview=self.preview_mode)
                                if self.geometry_source.currentData() == "splats" else None),
            "make_ae": self.after_effects.isChecked(), "name": project.data["title"] + (tr(" · Превью") if self.preview_mode else ""),
            "alignment": self.alignment,
            "undistort": self.export_plate.isChecked(), "stmaps": self.export_stmaps.isChecked(),
            "make_depth": self.export_depth.isEnabled() and self.export_depth.isChecked(),
            "mattes": self._ready_mattes() if self.export_mattes.isChecked() else (),
            "matte_root": matte_root(project),
        }

        def finish(result):
            self.recent_export = destination
            state["last_export"] = str(destination.relative_to(project.directory)) if (
                destination.is_relative_to(project.directory)) else str(destination)
            project.save()
            available = [kind.upper() for kind in ("json", "jsx", "fbx", "blend", "cinema4d", "c4d", "obj", "cloud",
                                                   "undistorted", "stmaps", "depth", "mattes") if kind in result]
            self._message(Message("Экспорт готов · {0} · {1}", ", ".join(available), destination))
            if result.get("warnings"):
                QMessageBox.warning(self, tr("Экспорт камеры"), "\n\n".join(self._render_message(w) for w in result["warnings"]))

        self._start("Экспорт камеры", lambda progress, cancel: export_shot(
            solution, project.frames_dir, destination, progress=progress, cancel=cancel, live=progress, **options),
            finish, live=options["undistort"])

    def _open_export(self) -> None:
        if self.recent_export:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.recent_export)))

    def _train_splats(self) -> None:
        if not self._range_matches_solution():
            return
        project, solution = self.project, self.solution
        preview = self.preview_mode
        destination = unique_folder(project.subdir("splats"), "scene-preview" if preview else "scene")
        selected_masks = solution.get("effective_masks_dir")
        masks = Path(selected_masks) if selected_masks and Path(selected_masks).is_dir() else None
        engine = self.splat_engine.currentData()
        options = splats.reconstruction_settings(
            self.splat_preset.currentData(), steps=self.splat_steps.value(), max_splats=self.splat_limit.value(),
            max_side=self.splat_pixel_limit.currentData(), max_frames=self.splat_frame_limit.value(),
        )

        def finish(result):
            project.set_splats(result, preview=preview)
            self._set_project_scene()
            self._preview_splats()
            self._message(Message("Сплат-сцена сохранена · {0:,} гауссиан", result["gaussians"]))

        self._start("Построение сплат-сцены", lambda progress, cancel: splats.build_splats(
            solution, project.frames_dir, destination, masks_dir=masks, progress=progress, cancel=cancel,
            live=progress, engine=engine, **options),
            finish, live=True)

    def _preview_splats(self) -> None:
        path = self.project.load_splat_path(preview=self.preview_mode) if self.project else None
        if path:
            self.external_scene = None
            self._set_project_scene()
            self.view_tabs.setCurrentIndex(1)
            self.scene_view.set_mode("splats")
            self._refresh()

    def _refine(self) -> None:
        project, solution = self.project, self.solution
        preview = self.preview_mode
        path = project.load_splat_path(preview=preview)
        if not path:
            return
        selected_masks = solution.get("effective_masks_dir")
        masks = Path(selected_masks) if selected_masks and Path(selected_masks).is_dir() else None

        def finish(refined):
            before = project.solution_path(preview, before_splats=True)
            if not before.exists():
                write_json(before, project._model_paths(solution, relative=True))
            project.save_solution(refined)
            self._set_solution(refined)
            self._message(Message("Проверка поз по сплат-сцене завершена."))

        self._start("Уточнение поз по сплатам", lambda progress, cancel: refine_splats(
            solution, project.frames_dir, path, masks_dir=masks, progress=progress, cancel=cancel, live=progress),
            finish, live=True)

    def _revert_refinement(self) -> None:
        before = self.project.solution_path(self.preview_mode, before_splats=True)
        try:
            solution = self.project.load_solution(before)
            if solution is None or solution.get("solve_token") != self.solution.get("solve_token"):
                raise ValueError(Message("Исходные позы принадлежат предыдущему расчёту."))
            self.project.save_solution(solution)
            before.unlink()
            self._set_solution(solution)
            self._message(Message("Восстановлены исходные позы камеры"))
        except (OSError, ValueError, KeyError) as exc:
            self._problem(error_text(exc))

    def _toggle_log(self, show: bool) -> None:
        self.log.setVisible(show)

    @staticmethod
    def _render_message(text: str) -> str:
        return render_text(text).strip()

    def _status_message(self, message: str) -> None:
        text = self._render_message(message)
        self.status.setText(text.splitlines()[0])
        self.status.setToolTip(text)

    def _active_job_node(self, ident: str | None):
        pass

    def _update_job_progress(self):
        if self._job_progress is None:
            return
        state = self._job_progress.snapshot()
        if state.percent is None:
            self.activity.setRange(0, 0)
        else:
            self.activity.setRange(0, 100)
            self.activity.setValue(state.percent)
        caption = progress_caption(state)
        self.job_progress_label.setText(compact_progress_caption(state))
        self.job_progress_label.setToolTip(caption)
        self.activity.setToolTip(caption)
        self.activity.setAccessibleName(caption)

    def _hide_job_progress(self):
        self._job_timer.stop()
        self._job_completion_timer.stop()
        self._job_progress = None
        self.activity.hide()
        self.job_progress_label.hide()
        self.job_progress_row.hide()

    @Slot(object)
    def _message(self, text: str) -> None:
        if isinstance(text, JobNode):
            if self.threads and not self.threads[1].cancel.is_set():
                self._active_job_node(text.id)
                if self._job_progress is not None:
                    self._job_progress.start_node(text.kind, text.index, text.total)
                    self._update_job_progress()
            return
        if isinstance(text, JobFrame):
            if (self._live_job and self.live_preview.isChecked() and self.threads
                    and not self.threads[1].cancel.is_set() and 0 <= text.index < len(self.project.frames)):
                self._live_request = text
                if not self._live_timer.isActive():
                    self._live_timer.start()
            return
        if not self._render_message(text):
            return
        self.last_message = text
        self._status_message(text)
        self.log_entries.append(text)
        self.log.appendPlainText(self._render_message(text))
        if self._job_progress is not None:
            self._job_progress.observe(text)
            self._update_job_progress()

    def _problem(self, text: str) -> None:
        self._message(text)
        QMessageBox.warning(self, APP_NAME, self._render_message(text))

    def _present_live(self):
        if self._live_read is not None:
            packet, future = self._live_read
            if not future.done():
                return
            self._live_read = None
            try:
                image = future.result()
            except (OSError, RuntimeError, ValueError):
                image = QImage()
            if not image.isNull():
                self._apply_live_frame(image, packet)
        if self._live_request is None:
            self._live_timer.stop()
            return
        packet, self._live_request = self._live_request, None
        if packet.png is not None:
            future = self._plate_pool.submit(QImage.fromData, packet.png)
        else:
            size = display_size(self.project.image_size, (min(1280, max(320, self.plate.width())),
                                                          max(180, self.plate.height())), self.plate.devicePixelRatioF())
            future = self._plate_pool.submit(read_plate, self.project.frame_path(packet.index), size)
        self._live_read = packet, future

    def _apply_live_frame(self, image, packet):
        if self._live_previous_view is None:
            self._live_previous_view = (self.view_tabs.currentIndex(),
                                        self.scene_view.follow_button.isChecked(), self.external_scene)
            self.view_tabs.setCurrentIndex(0)
            self.view_tabs.tabBar().setEnabled(False)
            self._refresh()
        self.plate.live_frame = image, packet
        self.plate._layout_chrome()
        self.plate.update()
        self.timeline.set_selected(packet.index)
        self._frame_caption(packet.index, None)
        self.frame_quality.setText(self._render_message(packet.caption))

    def _clear_live(self):
        self._live_timer.stop()
        self._live_request = None
        if self._live_read is not None:
            self._live_read[1].cancel()
            self._live_read = None
        previous, self._live_previous_view = self._live_previous_view, None
        self.plate.live_frame = None
        self.plate._layout_chrome()
        if previous is not None:
            view, follow, external_scene = previous
            if external_scene and self.external_scene != external_scene:
                self.external_scene = external_scene
                self.scene_view.set_scene(None, external_scene)
            self.view_tabs.tabBar().setEnabled(True)
            self.view_tabs.setCurrentIndex(view)
            self.scene_view.follow_button.setChecked(follow)
            self.timeline.set_selected(self.slider.value())
            self._frame_caption(self.slider.value(), self._solved_frame(self.slider.value()))
            self.plate.update()
            self._refresh()

    def _start(self, title: str, work, completed, *, live=False, job_kind=None) -> None:
        if self.threads:
            return
        self._leave_reference_pick()
        self._cancel_point_placement()
        self._pause_play()
        self.mode.setCurrentIndex(0)
        thread = QThread(self)
        worker = Worker(work)
        self.threads = (thread, worker)
        self._live_job = bool(live and self.project and self.project.frames)
        self.on_success = completed
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.message.connect(self._message)
        worker.succeeded.connect(self._succeeded)
        worker.failed.connect(self._failed)
        worker.done.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(self._idle)
        thread.finished.connect(thread.deleteLater)
        self._job_completion_timer.stop()
        self._job_progress = JobProgress(job_kind, title=title)
        self._update_job_progress()
        self._job_timer.start()
        self.activity.show()
        self.job_progress_label.show()
        self.job_progress_row.show()
        self.live_preview.setVisible(self._live_job)
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self._message(Message("{0}…", Message(title)))
        self._refresh()
        thread.start()

    @Slot(object)
    def _succeeded(self, result: object) -> None:
        self._active_job_node(None)
        self._live_job = False
        self._clear_live()
        if self._pending_close or self._close_dialog_open:
            self._deferred_job_success = self.on_success, result
            return
        self._deliver_job_success(self.on_success, result)

    def _deliver_job_success(self, completed, result):
        progress = self._job_progress
        try:
            completed(result)
        except Exception as exc:
            self._failed(error_text(exc), traceback.format_exc())
        else:
            if progress is not None and progress is self._job_progress:
                progress.finish()
                self._job_timer.stop()
                self._update_job_progress()

    @Slot(object, str)
    def _failed(self, details: str, trace: str) -> None:
        self._active_job_node(None)
        self._hide_job_progress()
        self._live_job = False
        self._clear_live()
        if trace and self._pending_close is None:
            self.log_entries.append(trace)
            self.log.appendPlainText(trace)
            self._problem(details)
        else:
            self._message(details or Message("Операция отменена."))

    @Slot()
    def _idle(self) -> None:
        if self.threads:
            # The native thread can still be finishing when this queued slot runs.
            self.threads[0].wait()
        self._live_job = False
        self._clear_live()
        self.threads = None
        self.on_success = None
        if self._job_progress is not None and self._job_progress.snapshot().finished:
            self._job_completion_timer.start()
        else:
            self._hide_job_progress()
        self.live_preview.hide()
        self.cancel_button.hide()
        if self._pending_close is None:
            self._refresh()
        elif self._pending_close[0] == "window":
            QTimer.singleShot(0, self.close)
        else:
            self._close_project()

    def _cancel(self) -> None:
        if self.threads:
            self.threads[1].cancel.set()
            self._active_job_node(None)
            if self._job_progress is not None:
                self._job_progress.cancel()
                self._update_job_progress()
            self._clear_live()
            self.cancel_button.setEnabled(False)
            self._message(Message("Отменяю операцию…"))

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._prepare_close("window"):
            event.ignore()
            return
        self._shutdown_window()
        super().closeEvent(event)

    def _shutdown_window(self) -> None:
        self._hide_job_progress()
        self._pause_play()
        self._plate_retry.stop()
        self._clear_matte_reads()
        self._split_frames.reset()
        self._plate_pool.shutdown(wait=False, cancel_futures=True)
        self.scene_view.shutdown()
        self.node_editor.shutdown()
