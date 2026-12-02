"""Graph-first workspace and preview of graph outputs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import cv2
from PySide6.QtCore import QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMenu, QPushButton, QSpinBox, QToolButton, QVBoxLayout, QWidget,
)

from .graph_frames import plate_stream
from .graph_runtime import GraphRunner
from .graph_shot import read_tracking_mask
from .graph_types import Camera, Clip, Context, FrameStream, Mesh, Splats, TrackingMask, Tracks
from .i18n import Message, error_text, pixel, render_text, tr
from .matte import RVM_CUDA_SETUP, RVM_SETUP, matte_runtime
from .node_catalog import CATALOG
from .node_editor import NodeEditor, PREVIEW_MODES, PreviewRequest, PreviewResult, _depth_output, _image, _label, _node, _output_type
from .node_graph import NAME_LIMIT, SPECS, load_graph, save_graph
from .node_thumbnails import NodeThumbnails
from .nodes.planar_tracker import CORNER_KEYS, picked_corners
from .planar_picker import PlanarDraft, PlanarEditTools
from .playback import DECODE_WORKERS, PreviewPlates
from .preview_media import PROXY_EDGE
from .project import ShotProject
from .shot_scene_splitter import ShotSceneSplitter
from .splats import ENGINE_NAMES, PRESETS, SURFACE_ENGINE_ERROR, splat_engine_installed
from .ui_icons import icon
from .viewer import ErrorTimeline
from .viewport import SceneViewport
from .viewport_controls import DisplayMenu, point_display_style


SCENE_TYPES = ("camera", "splats", "mesh")
DIAGNOSTIC_TYPES = frozenset((*SCENE_TYPES, "depth", "tracks"))
SHOT_LAYOUTS = (("2D", "image", "shot"), ("3D", "scene", "cube"), ("Шот + 3D", "split_scene", "split"))
SHOT_MODES = frozenset(key for _, key, _ in SHOT_LAYOUTS)
PLATE_MODES = tuple((caption, mode, glyph or "alpha") for caption, mode, glyph in PREVIEW_MODES)
PLATE_DISPLAYS = frozenset(mode for _, mode, _ in PLATE_MODES)
MATTE_TYPES = ("matte", "tracking_mask")
PLANAR_PICK_SIZE = 28


class NodeProperties(QWidget):
    """Create controls from the node's serializable parameter schema."""

    edited = Signal(str, object)
    planar_pick_requested = Signal(int)

    def __init__(self):
        super().__init__()
        self.setProperty("dynamicNodeCatalog", True)
        self.form = QFormLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.kind = None
        self._parameters = None
        self.controls = {}
        self.rows = {}
        self.browse_buttons = []
        self.planar_pick_buttons = {}
        self.project_dir = None

    def show_node(self, node, project_dir, *, hide=()):
        self.project_dir = project_dir
        parameters = SPECS[node.kind].parameters
        if node.kind != self.kind or parameters is not self._parameters:
            self.kind = node.kind
            self._parameters = parameters
            for _, _, control in self.controls.values():
                control.blockSignals(True)
            while self.form.rowCount():
                self.form.removeRow(0)
            self.controls.clear()
            self.rows.clear()
            self.browse_buttons.clear()
            self.planar_pick_buttons.clear()
            for parameter in parameters:
                if parameter.label:
                    self._add_control(parameter, node.params[parameter.key])
            self.refresh_icons()
        for parameter, label, control in self.controls.values():
            with QSignalBlocker(control):
                value = node.params[parameter.key]
                if isinstance(control, QComboBox):
                    for index, (text, _option) in enumerate(parameter.choices):
                        control.setItemText(index, tr(text))
                    control.setCurrentIndex(control.findData(value))
                elif isinstance(control, QCheckBox):
                    control.setText(tr(parameter.label))
                    control.setChecked(value)
                elif isinstance(control, QLineEdit):
                    control.setText(value)
                else:
                    control.setValue(value)
                    control.setSuffix(tr(parameter.suffix))
                    if parameter.special_value_text:
                        control.setSpecialValueText(tr(parameter.special_value_text))
            if label is not None:
                label.setText(tr(parameter.label))
            condition = parameter.visible_when
            visible = parameter.key not in hide and (condition is None or node.params[condition[0]] == condition[1])
            self.form.setRowVisible(self.rows[parameter.key], visible)
        for browse in self.browse_buttons:
            browse.setText(tr("Обзор…"))
        for corner, button in self.planar_pick_buttons.items():
            caption = tr("Указать угол {0}", CORNER_KEYS.index(corner) + 1)
            button.setToolTip(caption)
            button.setAccessibleName(caption)

    def refresh_icons(self):
        if self.planar_pick_buttons:
            target = icon("target", 16)
            for button in self.planar_pick_buttons.values():
                button.setIcon(target)

    def set_planar_picking(self, enabled, armed, *, editing):
        for corner, button in self.planar_pick_buttons.items():
            button.setEnabled(enabled)
            button.setChecked(armed == CORNER_KEYS.index(corner))
        if self.kind == "planar_tracker":
            for key, (_, _, control) in self.controls.items():
                control.setEnabled(not editing or key[:-2] in CORNER_KEYS)

    def _add_control(self, parameter, value):
        key = parameter.key
        if parameter.choices:
            control = QComboBox()
            for text, item in parameter.choices:
                control.addItem(tr(text), item)
            control.setCurrentIndex(control.findData(value))
            control.activated.connect(lambda _: self.edited.emit(key, control.currentData()))
        elif type(value) is bool:
            control = QCheckBox(tr(parameter.label))
            control.setChecked(value)
            control.toggled.connect(lambda state: self.edited.emit(key, state))
            self.form.addRow(control)
            self.controls[key] = parameter, None, control
            self.rows[key] = control
            return
        elif type(parameter.default) in (int, float):
            control = QSpinBox() if type(parameter.default) is int else QDoubleSpinBox(decimals=parameter.decimals)
            control.setKeyboardTracking(False)
            control.setRange(parameter.minimum, parameter.maximum)
            control.setSuffix(parameter.suffix)
            if parameter.step is not None:
                control.setSingleStep(parameter.step)
            control.setValue(value)
            control.valueChanged.connect(lambda amount: self.edited.emit(key, amount))
        else:
            control = QLineEdit(value)
            control.editingFinished.connect(lambda: self.edited.emit(key, control.text()))
            if parameter.file_filter:
                row = QHBoxLayout()
                row.addWidget(control, 1)
                browse = QPushButton(tr("Обзор…"))
                browse.clicked.connect(lambda: self._browse(control, parameter))
                self.browse_buttons.append(browse)
                row.addWidget(browse)
                caption = _label(tr(parameter.label))
                self.form.addRow(caption, row)
                self.controls[key] = parameter, caption, control
                self.rows[key] = row
                return
        caption = _label(tr(parameter.label))
        field = control
        if self.kind == "planar_tracker" and key[:-2] in CORNER_KEYS:
            field = QHBoxLayout()
            field.setSpacing(6)
            field.addWidget(control, 1)
            if key.endswith("_x"):
                corner = key[:-2]
                button = self.planar_pick_buttons[corner] = QToolButton(objectName="previewTool", checkable=True)
                button.setFixedSize(PLANAR_PICK_SIZE, PLANAR_PICK_SIZE)
                button.setIconSize(QSize(16, 16))
                index = CORNER_KEYS.index(corner)
                button.clicked.connect(lambda _checked=False: self.planar_pick_requested.emit(index))
                field.addWidget(button)
            else:
                field.addSpacing(PLANAR_PICK_SIZE + field.spacing())
        self.form.addRow(caption, field)
        self.controls[key] = parameter, caption, control
        self.rows[key] = field

    def _browse(self, control, parameter):
        chosen, _ = QFileDialog.getOpenFileName(self, tr(parameter.label), str(self.project_dir), tr(parameter.file_filter))
        if chosen:
            path = Path(chosen).resolve()
            value = path.relative_to(self.project_dir).as_posix() if path.is_relative_to(self.project_dir) else str(path)
            control.setText(value)
            self.edited.emit(parameter.key, value)


@dataclass
class WorkflowPreview(PreviewResult):
    spatial: Camera | Splats | Mesh | None = None
    points: tuple = ()
    camera: Camera | None = None
    quality_camera: Camera | None = None
    diagnostics: object = None
    source_size: tuple[int, int] | None = None


def _scene_camera(value):
    return value.camera if isinstance(value, (Splats, Mesh)) else value


def _camera_frame(camera, index):
    if camera is None:
        return None, None
    solution = camera.solution
    first, _last = solution.get("tracking_range", (0, 0))
    frames = solution.get("frames", ())
    offset = index - first
    frame = frames[offset] if 0 <= offset < len(frames) else None
    lens = solution.get("cameras", {}).get(str(frame.get("camera_id"))) if frame else None
    return frame, lens


class PreviewSource:
    """A preview worker keeps resolved values and existing decoded frames between requests."""

    def __init__(self, project, pool, solution, completed=None):
        self.project = ShotProject(project.directory, project.data.copy())
        self.plates = PreviewPlates(self.project, pool)
        self._runner = None
        self._streams = {}
        self._scenes = {}
        self._reviewed_spatial = {}
        self._completed = completed
        self.legacy_camera = Camera(Clip(self.project), solution) if solution else None

    def runner(self, graph):
        if self._runner is None:
            resolved = None
            if self._completed is not None and self._completed[0].evaluation_token is graph.evaluation_token:
                _, ident, value = self._completed
                resolved = {ident: value}
            self._completed = None
            self._runner = GraphRunner(Context(self.project, graph), resolved=resolved)
        elif self._runner.graph is not graph:
            dirty = self._runner.update_preview_graph(graph)
            if dirty:
                self._streams.clear()
                self._scenes.clear()
                self._reviewed_spatial = {key: result for key, result in self._reviewed_spatial.items()
                                          if key[0] not in dirty}
        return self._runner

    def review_spatial(self, runner, ident, port):
        key = ident, port
        if key not in self._reviewed_spatial:
            try:
                result = runner.evaluate(ident, port), ""
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                # Scrubbing must not resolve the same missing result again.
                result = None, error_text(exc)
            self._reviewed_spatial[key] = result
        return self._reviewed_spatial[key]

    review_camera = review_spatial

    def raw_plate(self, index, max_side):
        if not self.project.frames:
            return QImage()
        image = self.plates.image(index, max_side)
        if image.isNull():
            raise RuntimeError(Message("Не удалось прочитать кадр «{0}».", self.project.frame_path(index).name))
        return image

    def plate(self, clip, index, max_side):
        first, last = clip.project.tracking_range
        if not first <= index <= last:
            raise ValueError(Message("Кадр {0} находится за границами отрезка · {1}–{2}.", index + 1, first + 1, last + 1))
        if clip.camera is None and clip.image_reader is None and clip.project.frames_dir == self.project.frames_dir:
            return self.raw_plate(index, max_side)
        key = id(clip)
        if key not in self._streams:
            self._streams[key] = plate_stream(clip)
        return _image(self._streams[key].sample(index, max_side=max_side).pixels)

    def scene(self, runner, candidates, *, require_camera=False):
        key = candidates, require_camera
        if key not in self._scenes:
            self._scenes[key] = self.legacy_camera
            for ident, port in candidates:
                try:
                    value = runner.evaluate(ident, port)
                except (OSError, RuntimeError, ValueError, KeyError):
                    continue
                if isinstance(value, (Camera, Mesh)) or isinstance(value, Splats) and (not require_camera or value.camera):
                    self._scenes[key] = value
                    break
        return self._scenes[key]


def _preview_outputs(graph, target, selected, types, output=None):
    ordered = []
    seen = set()
    pending = [ident for ident in (target, selected) if ident is not None]
    next_node = 0
    while next_node < len(pending):
        ident = pending[next_node]
        next_node += 1
        node = _node(graph, ident)
        if node is None or ident in seen:
            continue
        seen.add(ident)
        ordered.append(node)
        pending.extend(link.source for port in SPECS[node.kind].inputs
                       if (link := graph.source(node.id, port.key)) is not None)
    ordered.extend(node for node in reversed(graph.nodes) if node.id not in seen)
    preferred = (target, output)
    candidates = [(node.id, port.key) for node in ordered for port in SPECS[node.kind].outputs
                  if port.type in types and (not port.explicit_preview or (node.id, port.key) == preferred)]
    if preferred in candidates:
        candidates.remove(preferred)
        candidates.insert(0, preferred)
    return tuple(candidates)


def _show_plate_pass(result, request, runner, mode):
    source, index, max_side = request.renderer, request.index, request.max_side
    if mode == "depth":
        if request.depth_node is None:
            raise ValueError(Message("Добавьте и подключите ноду «Карта глубины»."))
        stream = runner.evaluate(request.depth_node, request.depth_output)
        result.depth_status = stream.depth_status
        result.image = _image(stream.sample(index, max_side=max_side).display())
        result.source_size = stream.clip.project.image_size
        return
    error = None
    candidates = request.matte_nodes
    preferred = (request.target, request.target_output)
    if preferred in candidates:
        candidates = (preferred,)
    if request.plate_display is None and request.target is not None:
        candidates = (preferred,)
    for ident, output in candidates:
        try:
            value = runner.evaluate(ident, output)
            _show_value(result, value, mode, index, max_side, source)
            return
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            if error is None:
                error = exc
    if error is not None:
        raise error
    raise ValueError(Message("Подключите выход матте для этого режима."))


def _render_workflow(request):
    source, graph, index = request.renderer, request.graph, request.index
    runner = source.runner(graph)
    result = WorkflowPreview(QImage(), QImage())
    target = _node(graph, request.target)
    output = _output_type(graph, target, request.target_output) if target is not None else None
    mode = request.mode
    plate_mode = request.plate_display or ("image" if mode in SHOT_MODES else mode)
    reviewing_spatial = output in SCENE_TYPES and mode in SHOT_MODES
    reviewed = None
    try:
        if reviewing_spatial:
            reviewed, result.note = source.review_spatial(runner, target.id, request.target_output)
            if reviewed is not None:
                _show_value(result, reviewed, mode if plate_mode == "image" else "scene", index, request.max_side, source)
            if mode != "scene" and plate_mode == "image" and result.image.isNull():
                result.image = source.raw_plate(index, request.max_side)
        elif mode in ("scene", "split_scene"):
            result.spatial = source.scene(runner, request.scene_nodes)
            result.camera = _scene_camera(result.spatial)
            if result.spatial is None:
                result.note = Message("Покажите выход рассчитанной камеры, сплат-сцены или меша для 3D.")
            if mode == "split_scene" and plate_mode == "image":
                if output in ("image", "tracks"):
                    _show_value(result, runner.evaluate(target.id, request.target_output), "image",
                                index, request.max_side, source)
                elif result.camera is not None and result.camera.clip.camera is not None:
                    result.image = source.plate(result.camera.clip, index, request.max_side)
                    result.source_size = result.camera.clip.project.image_size
                else:
                    result.image = source.raw_plate(index, request.max_side)
        elif plate_mode != "image":
            _show_plate_pass(result, request, runner, plate_mode)
        elif target is None:
            result.image = source.raw_plate(index, request.max_side)
        else:
            # Shot mode can always inspect the source while a pinned effect is waiting for a render.
            if mode == "image" and output not in ("image", "tracks", *SCENE_TYPES):
                result.image = source.raw_plate(index, request.max_side)
            else:
                value = runner.evaluate(target.id, request.target_output)
                _show_value(result, value, mode, index, request.max_side, source)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        result.note = error_text(exc)
        try:
            if mode == "scene":
                return result
            result.image = source.raw_plate(index, request.max_side)
            result.source_size = None
        except (OSError, RuntimeError, ValueError):
            pass
    if mode == "split_scene" and plate_mode != "image":
        try:
            _show_plate_pass(result, request, runner, plate_mode)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            result.note = error_text(exc)
    if request.range_node is not None and graph.source(request.range_node, "z") is not None:
        try:
            stream = runner.input(request.range_node, "z")
            result.depth_status = stream.depth_status
            result.depth_thumb = _image(stream.sample(index, max_side=min(request.max_side, 640)).display())
        except (OSError, RuntimeError, ValueError, KeyError):
            pass
    if request.inspect_node is not None:
        if reviewing_spatial and request.inspect_node == target.id:
            result.diagnostics = reviewed
        else:
            try:
                port = request.target_output if request.inspect_node == request.target else None
                result.diagnostics = runner.evaluate(request.inspect_node, port)
            except (OSError, RuntimeError, ValueError, KeyError):
                pass
    if result.camera is not None or reviewing_spatial:
        result.quality_camera = result.camera
    elif request.scene_nodes or source.legacy_camera is not None:
        value = source.scene(runner, request.scene_nodes, require_camera=True)
        result.quality_camera = _scene_camera(value)
    return result


def _show_value(result, value, mode, index, max_side, source):
    if isinstance(value, (Camera, Splats, Mesh)) and mode in ("image", "scene", "split_scene"):
        camera = _scene_camera(value)
        result.camera = camera
        if mode != "image":
            result.spatial = value
        if mode != "scene" and camera is not None:
            result.image = source.plate(camera.clip, index, max_side)
            result.source_size = camera.clip.project.image_size
    elif isinstance(value, Clip) and mode == "image":
        result.image = source.plate(value, index, max_side)
        result.source_size = value.project.image_size
    elif isinstance(value, Tracks) and mode == "image":
        result.image = source.plate(value.clip, index, max_side)
        result.source_size = value.clip.project.image_size
        result.points = tuple((track, track.samples[index], False) for track in value.tracks if index in track.samples)
    elif isinstance(value, FrameStream) and value.kind == "matte" and mode in ("matte", "alpha"):
        sample = value.sample(index, max_side=max_side)
        result.note = getattr(sample, "note", None) or result.note
        if mode == "alpha":
            result.image = _image(np.rint(sample.pixels * 255))
        else:
            result.image = source.plate(value.clip, index, max_side)
            result.alpha = np.rint(sample.pixels * 65535).astype(np.uint16)
        result.source_size = value.clip.project.image_size
    elif isinstance(value, TrackingMask) and mode in ("matte", "alpha"):
        excluded = 255 - read_tracking_mask(value, index)
        height, width = excluded.shape
        factor = min(1., max_side / max(width, height))
        if factor < 1.:
            excluded = cv2.resize(excluded, (max(1, round(width * factor)), max(1, round(height * factor))),
                                  interpolation=cv2.INTER_AREA)
        if mode == "alpha":
            result.image = _image(excluded)
        else:
            result.image = source.plate(value.clip, index, max_side)
            result.alpha = excluded.astype(np.uint16) * 257
        result.source_size = value.clip.project.image_size
    else:
        raise ValueError(Message("Для этого режима выберите выход подходящего типа."))


class WorkflowEditor(NodeEditor):
    run_requested = Signal(str)
    mesh_export_requested = Signal(str)
    inline_context_changed = Signal()
    inline_frame_changed = Signal(int, bool)
    import_requested = Signal()
    planar_picker_requested = Signal(int)
    planar_applied = Signal(int)
    open_output_requested = Signal(str)
    seek_requested = Signal(int)
    default_mode = "image"
    preview_modes = PREVIEW_MODES
    grouped_catalog = True

    def __init__(self):
        self._preview_3d = None
        self._preview_pair = None
        self._shot_mode = "image"
        self._plate_display = "image"
        self._scene_display = None
        # A completed asset may request a different display without changing the saved choice.
        self._result_scene_mode = None
        self._applying_result_scene_mode = False
        self._marker_style = point_display_style(None)
        self._cloud_style = point_display_style(None)
        self._preview_layout = None
        self._scene_key = None
        self._pending_scene_frame = None
        self._quality_key = None
        self._request_context = None
        self._completed_preview = None
        self._decode_pool = ThreadPoolExecutor(max_workers=DECODE_WORKERS, thread_name_prefix="preview-plate")
        self.diagnostics = (None, None)
        self.graph_frame = None
        self._depth_runtime = False
        self._output_paths = {}
        self.inline_workbench = None
        self.inline_candidate = None
        self._inline_request = self._inline_note = None
        self._want_inline = True
        self._preview_locked = False
        self._planar_draft = None
        self._planar_navigation = None
        self._thumbnails = None
        super().__init__()
        self._thumbnails = NodeThumbnails(self.canvas, self._thumbnail_frame)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([360, 430])

    def _build_workspace(self):
        super()._build_workspace()
        self._setup_plate_controls(self.plate)
        self._preview_pair = ShotSceneSplitter()
        self.preview_stack.removeWidget(self.plate)
        self._preview_pair.mount_shot(self.plate)
        self._in_preview_stack(self._preview_pair)
        self.error_timeline = ErrorTimeline()
        self.error_timeline.setMinimumHeight(48)
        self.error_timeline.setMaximumHeight(60)
        self.error_timeline.frame_clicked.connect(self.seek_requested)
        self.error_timeline.hide()
        self.viewer_layout.addWidget(self.error_timeline)
        self.planar_tools = PlanarEditTools(self)
        self.viewer_layout.insertWidget(self.viewer_layout.indexOf(self.preview_stack) + 1, self.planar_tools)
        self.planar_tools.show_draft(None)
        self.planar_tools.apply_requested.connect(self._apply_planar_edit)
        self.planar_tools.cancel_requested.connect(self.cancel_planar_edit)
        self.planar_tools.undo_requested.connect(self._undo_planar_edit)
        self.planar_tools.clear_requested.connect(self._clear_planar_edit)
        self.plate.planar_corner_changed.connect(self._change_planar_corner)
        self._planar_escape = QShortcut(QKeySequence("Escape"), self, self.cancel_planar_edit,
                                        context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._planar_escape.setEnabled(False)

    def _build_preview_controls(self, _bar):
        # The layout and display menus are part of the viewport navigation.
        pass

    def _refresh_preview_controls(self):
        for menu in self._viewport_layout_menus():
            menu.refresh_appearance()

    def _viewport_layout_menus(self):
        viewports = (getattr(self, "plate", None), self._preview_3d)
        if self.inline_workbench is not None:
            viewports += (self.inline_workbench.preview.plate, self.inline_workbench.scene_view)
        return (view.layout_menu for view in viewports if getattr(view, "layout_menu", None) is not None)

    def _setup_layout_menu(self, view):
        menu = DisplayMenu(SHOT_LAYOUTS, view, title="Раскладка вьюпортов")
        menu.changed.connect(self._choose_shot_layout)
        menu.set_mode(self._shot_mode)
        view.mount_layout_menu(menu)

    def _setup_plate_controls(self, plate):
        if plate.display_menu is None:
            plate.enable_display_menu(PLATE_MODES)
            plate.display_changed.connect(self._choose_plate_display)
            plate.marker_style_changed.connect(self._change_tracking_markers)
            self._setup_layout_menu(plate)
        plate.set_tracking_marker_style(self._marker_style)

    def _change_tracking_markers(self, value):
        self._marker_style = value
        self.plate.set_tracking_marker_style(value)
        if self.inline_workbench is not None:
            self.inline_workbench.preview.plate.set_tracking_marker_style(value)

    def _setup_scene_controls(self, view):
        self._setup_layout_menu(view)
        view.point_style_changed.connect(self._change_cloud_points)
        view.mode_combo.currentIndexChanged.connect(lambda _: self._change_scene_display(view))
        view.set_cloud_point_style(self._cloud_style)
        if self._scene_display is not None:
            view.set_mode(self._scene_display)

    def _change_cloud_points(self, value):
        self._cloud_style = value
        if self._preview_3d is not None:
            self._preview_3d.set_cloud_point_style(value)
        if self.inline_workbench is not None and self.inline_workbench.scene_view is not None:
            self.inline_workbench.scene_view.set_cloud_point_style(value)

    def _change_scene_display(self, view):
        if view is self._preview_3d:
            if self._applying_result_scene_mode:
                return
            self._result_scene_mode = None
            if isinstance(self._scene_key, Mesh):
                return
        mode = view.mode_combo.currentData()
        if mode == self._scene_display or mode not in ("points", "splats"):
            return
        self._scene_display = mode
        inline_scene = self.inline_workbench.scene_view if self.inline_workbench is not None else None
        for other in (self._preview_3d, inline_scene):
            if other is not None and other is not view:
                other.set_mode(mode)

    def mount_timeline(self, slider):
        self.error_timeline.bind_slider(slider)
        self.error_timeline.scrub_started.connect(lambda: slider.setSliderDown(True))
        self.error_timeline.scrub_finished.connect(lambda: slider.setSliderDown(False))
        self.viewer_layout.insertWidget(self.viewer_layout.indexOf(self.error_timeline) + 1, slider)

    def set_frame(self, index, **kwargs):
        if self.planar_editing and (index != self._index or kwargs.get("playing")):
            self.cancel_planar_edit(refresh=False)
            self._show_inspector()
        self.error_timeline.set_selected(index)
        super().set_frame(index, **kwargs)

    def set_active(self, enabled):
        if not enabled:
            self.cancel_planar_edit(refresh=False)
        super().set_active(enabled)
        self._thumbnails.schedule()

    def _selected_changed(self, ident):
        if self.planar_editing and ident != self._planar_draft.node_id:
            self.cancel_planar_edit(refresh=False)
        super()._selected_changed(ident)

    def set_idle(self, idle):
        if not idle:
            self.cancel_planar_edit(refresh=False)
        super().set_idle(idle)
        self._thumbnails.schedule()

    def _thumbnail_frame(self):
        if (self._closed or not self.active or not self._idle or self._playing or self._scrubbing
                or self._context is None or self._renderer is None):
            return None
        project = self._renderer.project
        if 0 <= self._index < len(project.frames):
            return project, self.graph, self._index
        return None

    def _build_inspector(self):
        super()._build_inspector()
        self.properties = NodeProperties()
        self.properties.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.properties.edited.connect(self._change_property)
        self.properties.planar_pick_requested.connect(self.planar_picker_requested)
        self._port_menu = QMenu(self.pin_button)
        self._port_menu.triggered.connect(lambda action: self.pin(self.canvas.selected_id, action.data()))
        self._port_choices = ()
        layout = self.inspector.layout()
        self._name_node = None
        self.node_name = QLineEdit(objectName="nodeName", maxLength=NAME_LIMIT)
        self.node_name.setAccessibleName("Имя ноды")
        self.rename_action = self.node_name.addAction(icon("rename", 16), QLineEdit.ActionPosition.TrailingPosition)
        self.rename_action.triggered.connect(self._focus_name)
        self.node_name.editingFinished.connect(self._commit_name)
        self.node_name.returnPressed.connect(self.canvas.setFocus)
        QShortcut(QKeySequence("F2"), self.canvas, self._focus_name,
                  context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence("Escape"), self.node_name, self._cancel_name, context=Qt.ShortcutContext.WidgetShortcut)
        layout.insertWidget(0, self.node_name)
        layout.insertWidget(layout.indexOf(self.pages), self.properties)
        self.project_objects = QComboBox()
        self.project_objects.setAccessibleName("Объект для матте")
        self.project_objects.activated.connect(lambda _: self._edit(object_id=self.project_objects.currentData()))
        self.run_node = QPushButton("Выполнить ноду", objectName="primary")
        self.run_node.clicked.connect(lambda: self.run_requested.emit(self.canvas.selected_id))
        self.mesh_export = QPushButton("Экспортировать меш")
        self.mesh_export.clicked.connect(lambda: self.mesh_export_requested.emit(self.canvas.selected_id))
        self.open_result = QPushButton("Открыть папку результата")
        self.open_result.clicked.connect(lambda: self.open_output_requested.emit(self.canvas.selected_id))
        self.import_footage = QPushButton("Импорт видео")
        self.import_footage.clicked.connect(self.import_requested)
        self.inline_view = QPushButton("Редактировать во вьюпорте")
        self.inline_view.clicked.connect(self._toggle_inline_view)
        self.planar_edit_button = QPushButton("Редактировать углы")
        self.planar_edit_button.clicked.connect(lambda: self.planar_picker_requested.emit(-1))
        layout.insertWidget(layout.indexOf(self.properties), self.planar_edit_button)
        self.gap = QPushButton("Следующий пропуск")
        self.gap.clicked.connect(lambda: self._camera_jump(True))
        self.peak = QPushButton("Кадр с наибольшей P95")
        self.peak.clicked.connect(lambda: self._camera_jump(False))
        self.inline_host = QWidget()
        self.inline_layout = QVBoxLayout(self.inline_host)
        self.inline_layout.setContentsMargins(0, 0, 0, 0)
        for widget in (self.project_objects, self.import_footage, self.inline_view, self.inline_host, self.run_node,
                       self.mesh_export, self.open_result, self.gap, self.peak):
            layout.insertWidget(layout.count() - 2, widget)
        self._show_inspector()

    def _read_graph(self, project):
        return load_graph(project, starter=False, workflow=True)

    def _write_graph(self, graph):
        save_graph(self.project, graph, workflow=True)

    def _set_graph(self, graph):
        old = self.graph
        if self._pinned is not None and _node(graph, self._pinned) is None:
            self._preview_locked = False
        if not self._graph_available or old.evaluation_token is not graph.evaluation_token:
            self.cancel_planar_edit(refresh=False)
            super()._set_graph(graph)
            return
        # Display edits keep in-flight renders and the active tool intact.
        self.graph = graph
        self.canvas.set_graph(graph)
        if any(ident and old.node(ident).name != graph.node(ident).name
               for ident in (self.canvas.selected_id, self._pinned)):
            self._update_node_labels()
            self._show_inspector()

    def _default_preview(self, graph):
        for node in graph.nodes:
            spec = SPECS[node.kind]
            if CATALOG[node.kind].auto_preview and all(port.optional or graph.source(node.id, port.key)
                                                       for port in spec.inputs):
                return node.id, spec.outputs[0].key
        return next(((node.id, "image") for node in graph.nodes if node.kind == "footage"), None)

    def set_project(self, project, workspace=None):
        self.cancel_planar_edit(refresh=False)
        self._thumbnails.reset()
        self._name_node = None
        self._output_paths.clear()
        self._completed_preview = None
        self._scene_key = None
        self._pending_scene_frame = None
        self._result_scene_mode = None
        self._quality_key = None
        self._request_context = None
        self.diagnostics = (None, None)
        self.graph_frame = None
        state = workspace or {}
        self._preview_locked = (isinstance(state.get("node_preview"), str)
                                and state.get("node_preview_locked", True) is True)
        legacy = state.get("node_preview_mode")
        layout = state.get("shot_layout", legacy)
        display = state.get("plate_display", legacy)
        self._shot_mode = layout if isinstance(layout, str) and layout in SHOT_MODES else "image"
        # Older projects stored both the layout and the last pass in node_preview_mode.
        if "plate_display" not in state and legacy in ("scene", "split_scene"):
            self._shot_mode = legacy
        self._plate_display = display if isinstance(display, str) and display in PLATE_DISPLAYS else "image"
        scene_display = state.get("viewport_scene_display")
        self._scene_display = scene_display if scene_display in ("points", "splats") else None
        inherited = project.data.get("point_style") if project is not None else None
        self._change_tracking_markers(point_display_style(state.get("viewport_tracking_markers"), inherited))
        self._change_cloud_points(point_display_style(state.get("viewport_cloud_points"), inherited))
        if self._preview_3d is not None:
            self._preview_3d.set_scene(None, None)
        self._layout_viewport("image")
        super().set_project(project, {**state, "node_preview_mode": self._combined_view_mode()})
        target = _node(self.graph, self._pinned)
        if target and self._mode in SHOT_MODES and (CATALOG[target.kind].auto_preview or target.kind == "planar_tracker"):
            self.canvas.select_node(target.id)
        self._layout_viewport(self._mode)
        self._present_quality(None)

    def workspace_values(self):
        return {**super().workspace_values(), "shot_layout": self._shot_mode, "plate_display": self._plate_display,
                "node_preview_locked": self._preview_locked,
                "viewport_scene_display": self._scene_display, "viewport_tracking_markers": self._marker_style,
                "viewport_cloud_points": self._cloud_style}

    @property
    def planar_editing(self):
        return self._planar_draft is not None

    def begin_planar_edit(self, node, index, image, size, corner):
        corners = tuple((node.params[key + "_x"], node.params[key + "_y"]) for key in CORNER_KEYS)
        self._planar_draft = PlanarDraft(node.id, index, corners)
        self._planar_navigation = self.plate._manual_scale, self.plate._pan, self.plate.hand.isChecked()
        self._desired = self._submitted = None
        self._layout_viewport("image")
        self._show_layout_choice("image")
        self.plate.set_display_mode("image")
        self.plate.set_object_matte(None, ())
        self.plate.set_content(image, None, None, None, set(), size)
        self.plate.reset_navigation()
        self.plate.hand.setChecked(False)
        self.preview_note.hide()
        for button in (self.plate.display_button, self.plate.layout_button):
            button.setEnabled(False)
        self._planar_escape.setEnabled(True)
        self.arm_planar_corner(corner)
        self._update_node_labels()
        self._show_inspector()

    def arm_planar_corner(self, corner):
        if self.planar_editing:
            self._planar_draft.armed = corner
            if corner is not None:
                self.plate.hand.setChecked(False)
            self._refresh_planar_tools()
            self.plate.setFocus(Qt.FocusReason.OtherFocusReason)

    def cancel_planar_edit(self, *, refresh=True):
        if not self.planar_editing:
            return
        self._planar_draft = None
        self.plate.set_planar_corners(None)
        self.planar_tools.show_draft(None)
        self._planar_escape.setEnabled(False)
        self.plate._manual_scale, self.plate._pan, hand = self._planar_navigation
        self._planar_navigation = None
        self.plate.hand.setChecked(hand)
        for button in (self.plate.display_button, self.plate.layout_button):
            button.setEnabled(True)
        self._sync_preview_mode(request=False)
        self._layout_viewport(self._mode)
        self.plate._layout_chrome()
        self._update_node_labels()
        self._submitted = None
        if refresh:
            self._show_inspector()
            self._queue_preview()

    def _inspector_node(self, node):
        draft = self._planar_draft
        if draft is None or draft.node_id != node.id:
            return node
        params = {**node.params, "reference": draft.index + 1}
        for key, point in zip(CORNER_KEYS, draft.corners, strict=True):
            if point is not None:
                params[key + "_x"], params[key + "_y"] = point
        return replace(node, params=params)

    def _refresh_planar_tools(self):
        draft = self._planar_draft
        if draft.armed is None:
            draft.armed = next((i for i, point in enumerate(draft.corners) if point is None), None)
        self.plate.set_planar_corners(draft.corners, draft.armed, draft.valid)
        self.planar_tools.show_draft(draft)
        self.properties.show_node(self._inspector_node(self.graph.node(draft.node_id)), self.project.directory)
        self.properties.set_planar_picking(True, draft.armed, editing=True)

    def _change_planar_corner(self, index, x, y, finished):
        if self.planar_editing:
            self._planar_draft.set_corner(index, x, y, finished=finished)
            self._refresh_planar_tools()

    def _change_property(self, key, value):
        draft = self._planar_draft
        corner, _, axis = key.rpartition("_")
        if draft is not None and corner in CORNER_KEYS and axis in ("x", "y"):
            params = self._inspector_node(self.graph.node(draft.node_id)).params
            x = value if axis == "x" else params[corner + "_x"]
            y = value if axis == "y" else params[corner + "_y"]
            self._change_planar_corner(CORNER_KEYS.index(corner), x, y, True)
        else:
            self._edit(**{key: value})

    def _undo_planar_edit(self):
        if self.planar_editing:
            self._planar_draft.undo()
            self._refresh_planar_tools()

    def _clear_planar_edit(self):
        if self.planar_editing:
            self._planar_draft.clear()
            self._refresh_planar_tools()

    def _apply_planar_edit(self):
        draft = self._planar_draft
        if draft is None or not draft.valid:
            return
        frame = draft.index + 1
        updated = self.graph.edit(draft.node_id, **picked_corners(draft.corners, frame))
        if updated == self.graph:
            self.cancel_planar_edit()
        elif self.commit_graph(updated):
            self.planar_applied.emit(frame)

    @property
    def inline_visible(self):
        return self.inline_workbench is not None and self.preview_stack.currentWidget() is self.inline_workbench.preview

    def attach_inline(self, workbench):
        self.inline_workbench = workbench
        self._setup_plate_controls(workbench.preview.plate)
        scene = workbench.scene_view
        if scene is not None:
            if getattr(scene, "layout_menu", None) is None:
                self._setup_scene_controls(scene)
            else:
                scene.set_cloud_point_style(self._cloud_style)
                if self._scene_display is not None:
                    scene.set_mode(self._scene_display)
        self._inline_note = None
        self.inline_layout.addWidget(workbench.tool_panel)
        workbench.tool_panel.show()
        self.set_inline_preview(self._want_inline)

    def detach_inline(self):
        workbench = self.inline_workbench
        if workbench is None:
            return
        self.inline_workbench = None
        self._sync_preview_mode(request=False)
        self._layout_viewport(self._mode)
        self.preview_stack.removeWidget(workbench.preview)
        self.inline_layout.removeWidget(workbench.tool_panel)
        workbench.preview.setParent(workbench)
        workbench.tool_panel.setParent(workbench)
        self._show_inspector()
        self._queue_preview()

    def inline_note(self, note):
        self._inline_note = note
        self._show_inspector()

    def _toggle_inline_view(self):
        ident = self.canvas.selected_id
        if self.inline_visible and self.inline_workbench.node_id == ident:
            self.set_inline_preview(False)
        else:
            self._set_inline_candidate(ident)
            self.set_inline_preview(True)

    def set_inline_preview(self, enabled):
        if self.planar_editing:
            return
        self._want_inline = bool(enabled)
        workbench = self.inline_workbench
        if enabled and workbench is not None and workbench.node_id == self.inline_candidate:
            self._in_preview_stack(workbench.preview)
            self.preview_note.hide()
            workbench.preview.plate.set_display_mode("image")
            self._show_layout_choice(workbench.shot_view_mode)
        elif workbench is not None and self.inline_visible:
            self._submitted = None
            self._sync_preview_mode(request=False)
            self._layout_viewport(self._mode)
        self._update_node_labels()
        self._show_inspector()
        self._queue_preview()

    def _set_mode(self, mode, *, request=True):
        if isinstance(mode, str) and mode in SHOT_MODES:
            self._shot_mode = mode
        if isinstance(mode, str) and mode in PLATE_DISPLAYS:
            self._plate_display = mode
        self._sync_preview_mode(request=request)

    def _combined_view_mode(self):
        return self._plate_display if self._shot_mode == "image" else self._shot_mode

    def _sync_preview_mode(self, *, request=True):
        if self.planar_editing:
            return
        self._mode = self._combined_view_mode()
        self._show_layout_choice(self._shot_mode)
        if hasattr(self, "plate"):
            self.plate.set_display_mode(self._plate_display)
        if request:
            if self.inline_visible:
                self._want_inline = False
                self._submitted = None
            self._layout_viewport(self._mode)
            self._update_node_labels()
            self._queue_preview()

    def _choose_plate_display(self, mode):
        if self.inline_visible and mode == "image":
            return
        if self.inline_visible:
            self._shot_mode = self.inline_workbench.shot_view_mode
        self._plate_display = mode
        self._sync_preview_mode()

    def _show_layout_choice(self, mode):
        for menu in self._viewport_layout_menus():
            menu.set_mode(mode)

    def _choose_shot_layout(self, mode):
        if mode not in SHOT_MODES:
            return
        self._shot_mode = mode
        showing_inline = self.inline_visible and self.inline_workbench.choose_preview_mode(mode)
        self._sync_preview_mode(request=not showing_inline)

    def update_inputs(self, solution, meter_scale, objects, edits, *, idle, depth_runtime):
        self.set_idle(idle)
        self._depth_runtime = depth_runtime
        self._objects = tuple(objects)
        key = (id(self.project), id(solution), self.project.tracking_range) if self.project is not None else None
        if self._context != key:
            self._context = key
            self._renderer = (PreviewSource(self.project, self._decode_pool, solution, self._completed_preview)
                              if self.project is not None else None)
            self._completed_preview = None
            self._present_quality(None)
        self.plate.allow_import = idle
        self.plate.empty_import.setEnabled(idle)
        self.plate.empty_open.setEnabled(idle)
        self._show_inspector()
        self._update_node_labels()
        self._queue_preview()

    def invalidate_results(self, completed=None):
        self._thumbnails.reset()
        self._context = None
        self._desired = None
        self._pending_scene_frame = None
        self._completed_preview = completed
        self._depth_status = None
        self._source_thumbnail = QImage()
        self.diagnostics = (None, None)

    def output_saved(self, node_id, path):
        self._output_paths[node_id] = path
        self._show_inspector()

    def output_path(self, node_id):
        return self._output_paths.get(node_id)

    def refresh_appearance(self):
        super().refresh_appearance()
        self.properties.refresh_icons()
        if self.planar_editing:
            self._refresh_planar_tools()
        self._preview_pair.refresh_language()
        self.rename_action.setIcon(icon("rename", 16))
        if self._preview_3d is not None:
            self._preview_3d.refresh_theme()
            self._preview_3d.refresh_language()

    def _focus_name(self):
        if self._name_node is not None and self.node_name.isEnabled():
            self.node_name.setFocus(Qt.FocusReason.ShortcutFocusReason)
            self.node_name.selectAll()

    def _cancel_name(self):
        node = _node(self.graph, self._name_node)
        self.node_name.setText(node.name if node else "")
        self.canvas.setFocus()

    def _commit_name(self):
        node = _node(self.graph, self._name_node)
        if node is None or not self.node_name.isModified():
            return
        self.node_name.setModified(False)
        try:
            updated = self.graph.rename(node.id, self.node_name.text())
            if updated is not self.graph:
                self.commit_graph(updated)
        except ValueError as exc:
            self.error.emit(error_text(exc))
        self.node_name.setText(self.graph.node(node.id).name)

    def _update_node_labels(self):
        captions = {}
        for node in self.graph.nodes:
            if node.kind == "clip_range":
                first, last = node.params["first"], node.params["last"]
                captions[node.id] = f"{first}–{last or '…'}"
            elif node.kind == "solve_camera":
                captions[node.id] = tr("Превью" if node.params["profile"] == "preview" else "Полный расчёт")
            elif node.kind == "combine_mattes":
                modes = dict((value, text) for text, value in SPECS[node.kind].parameters[0].choices)
                captions[node.id] = tr(modes[node.params["operation"]])
            elif node.kind == "footage" and self.project and self.project.frames:
                captions[node.id] = self.project.data["title"]
            elif node.kind == "matte" and node.params["source"] == "project":
                obj = self._matte_object(node.params["object_id"])
                captions[node.id] = obj.name if obj else tr("Матте из проекта")
        self.canvas.set_subtitles(captions)
        self.canvas.set_preview_node(self._pinned)
        target = _node(self.graph, self._pinned)
        node = _node(self.graph, self.inline_workbench.node_id) if self.inline_visible else None
        if self._planar_draft is not None:
            self.preview_label.setText(tr("Углы плоскости · кадр {0}", self._planar_draft.index + 1))
        elif node is not None:
            self.preview_label.setText(node.name or tr(SPECS[node.kind].title))
        elif target is not None:
            spec = SPECS[target.kind]
            name = target.name or tr(spec.title)
            if spec.outputs and (target.name or len(spec.outputs) > 1):
                port = next((p for p in spec.outputs if p.key == self._pinned_output), spec.outputs[0])
                name = f"{name} · {tr(port.label)}"
            self.preview_label.setText(tr("Выход · {0}", name))
        else:
            self.preview_label.clear()

    def _show_inspector(self):
        super()._show_inspector()
        if not hasattr(self, "properties"):
            return
        node = _node(self.graph, self.canvas.selected_id)
        self.title.setVisible(node is None)
        self.node_name.setVisible(node is not None)
        draft = self._planar_draft
        editing = draft is not None and node is not None and draft.node_id == node.id
        if node is not None:
            type_name = tr(SPECS[node.kind].title)
            self.node_name.setPlaceholderText(type_name)
            self.node_name.setToolTip(tr("Имя ноды · {0} (F2)", type_name))
            self.rename_action.setToolTip(tr("Переименовать ноду (F2)"))
            self.node_name.setEnabled(self._idle and self._graph_available and not editing)
            if self._name_node != node.id or not self.node_name.isModified() and self.node_name.text() != node.name:
                self.node_name.setText(node.name)
        self._name_node = node.id if node else None
        specialized = node is not None and node.kind in ("refine", "z_range")
        self.pages.setVisible(specialized)
        self.properties.setVisible(node is not None and not specialized)
        self.properties.setEnabled(self._idle and self._graph_available)
        for item in (self.import_footage, self.inline_view, self.planar_edit_button, self.run_node, self.mesh_export,
                     self.project_objects, self.open_result, self.gap, self.peak):
            item.hide()
        if node is None:
            self.inline_host.hide()
            self._set_inline_candidate(None)
            return
        definition = CATALOG[node.kind]
        spec = definition.spec
        scoped_editor = definition.inline_tool and node.params.get("source", "node") == "node"
        missing = [port.label for port in spec.inputs if not port.optional and self.graph.source(node.id, port.key) is None]
        inline_ready = scoped_editor and not missing
        if not inline_ready or self._preview_locked and node.id != self.inline_candidate:
            self._set_inline_candidate(None)
        else:
            self._set_inline_candidate(node.id)
        mounted = self.inline_workbench is not None and self.inline_workbench.node_id == self.inline_candidate
        showing_editor = mounted and self.inline_visible
        self.inline_view.setText(tr("Показать закреплённый выход" if showing_editor else "Редактировать во вьюпорте"))
        self.inline_view.setVisible(bool(inline_ready and (not showing_editor or self._pinned is not None)))
        self.inline_view.setEnabled(self._idle)
        if not specialized:
            controls_in_tool = ("refine", "edge_width") if mounted and definition.inline_tool == "matte" else ()
            self.properties.show_node(self._inspector_node(node), self.project.directory, hide=controls_in_tool)
            self.inspector_note.clear()
            self.inspector_note.hide()
        if node.kind == "export_geometry" and not any(self.graph.source(node.id, port.key) for port in spec.inputs):
            missing = ["Камера или сплаты"]
        rvm_device = node.params.get("device", "auto")
        rvm_ready = node.kind != "rvm_matte" or matte_runtime("rvm", device=rvm_device) is not None
        note = ""
        if missing:
            note = tr("Подключите входы · {0}", ", ".join(tr(name) for name in missing))
        elif node.kind == "depth" and not self._depth_runtime:
            note = tr("Для глубины по видео запустите Setup-Passes.ps1 -Depth.")
        elif not rvm_ready:
            note = tr(RVM_CUDA_SETUP if rvm_device == "gpu" else RVM_SETUP)
        elif node.kind == "build_splats":
            preset = PRESETS.get(node.params["preset"])
            engine, representation = node.params["engine"], node.params["representation"]
            if engine == "brush" and representation == "2dgs":
                note = tr(SURFACE_ENGINE_ERROR)
            elif not splat_engine_installed(engine, representation):
                note = tr("Выбранный движок сплатов не установлен.")
            elif preset:
                note = tr("{0:,} шагов · до {1:,} гауссиан · до {2} кадров · до {3} px",
                          preset["steps"], preset["max_splats"], preset["max_frames"], preset["max_side"])
        if self.diagnostics[0] == node.id and not missing:
            note = self._inspector_diagnostics(self.diagnostics[1]) or note
        if scoped_editor and self._inline_note:
            note = render_text(self._inline_note)
        if note:
            self.inspector_note.setText(note)
            self.inspector_note.show()
        can_edit = self._idle and not missing
        port_choices = tuple((tr(port.label), port.key) for port in spec.outputs) if len(spec.outputs) > 1 else ()
        if port_choices != self._port_choices:
            self._port_choices = port_choices
            self._port_menu.clear()
            for label, port in port_choices:
                self._port_menu.addAction(label).setData(port)
            self.pin_button.setMenu(self._port_menu if port_choices else None)
        self.pin_button.setVisible(bool(spec.outputs))
        self.pin_button.setEnabled(not missing and not editing)
        self.import_footage.setVisible(node.kind == "footage")
        self.import_footage.setEnabled(self._idle)
        self.planar_edit_button.setVisible(node.kind == "planar_tracker")
        self.planar_edit_button.setEnabled(can_edit)
        self.properties.set_planar_picking(can_edit, draft.armed if editing else None, editing=editing)
        if editing:
            self.restore_parameters.setEnabled(False)
        if mounted:
            self.inline_workbench.plate.allow_import = self._idle
        self.inline_host.setVisible(mounted)
        self.inline_host.setEnabled(self._idle)
        self.run_node.setVisible(definition.runnable and not (mounted and definition.inline_tool == "matte"))
        action = {"solve_camera": "Рассчитать камеру", "rvm_matte": "Рассчитать матте",
                  "reconstruct_mesh": "Построить меш"}.get(node.kind, "Выполнить ноду")
        self.run_node.setText(tr("Экспортировать" if definition.output else action))
        self.run_node.setEnabled(can_edit and not editing and rvm_ready and (node.kind != "depth" or self._depth_runtime))
        self.mesh_export.setVisible(node.kind == "reconstruct_mesh")
        self.mesh_export.setText(tr("Экспортировать меш"))
        self.mesh_export.setEnabled(can_edit and self.diagnostics[0] == node.id and isinstance(self.diagnostics[1], Mesh))
        self.open_result.setVisible(node.id in self._output_paths)
        if node.kind == "matte" and node.params["source"] == "project":
            self._update_matte_objects(self.project_objects, node.params["object_id"])
            self.project_objects.setEnabled(self._idle)
            self.project_objects.show()

    def _set_inline_candidate(self, ident):
        if ident != self.inline_candidate:
            self.inline_candidate = ident
            self._inline_note = None
            self._want_inline = ident is not None
        request = id(self.project), self.graph.evaluation_token, ident
        if request != self._inline_request:
            self._inline_request = request
            self.inline_context_changed.emit()

    def _inspector_diagnostics(self, value):
        if isinstance(value, Camera):
            summary = value.solution.get("summary", {})
            frames = value.solution.get("frames", ())
            first, last = value.clip.project.tracking_range
            p95 = summary.get("p95_error_px")
            self.gap.setVisible(bool(value.tracking_gaps))
            self.peak.setVisible(value.highest_error_frame is not None)
            note = tr("Кадры {0}–{1} · Позы {2}/{3} · P95 {4}", first + 1, last + 1,
                      len(frames) - len(value.tracking_gaps), len(frames), pixel(p95))
            if interpolated := summary.get("interpolated_frames"):
                note += "\n" + tr("Интерполировано кадров · {0}", interpolated)
            return note
        if isinstance(value, FrameStream) and value.depth_status is not None:
            status = value.depth_status
            return tr("Глубина готова · кадры {0}–{1}", status.first + 1, status.last + 1)
        if isinstance(value, Tracks):
            return tr("2D-треков · {0}", len(value.tracks))
        if isinstance(value, Mesh):
            counts = value.info["fusion"]
            return tr("{0:,} вершин · {1:,} треугольников", counts["vertices"], counts["triangles"])
        if isinstance(value, Splats) and value.info and isinstance(value.info.get("gaussians"), int):
            info = value.info
            if backend := ENGINE_NAMES.get(info.get("backend")):
                note = tr("{0} · {1:,} гауссиан · {2} кадров обучения",
                          backend, info["gaussians"], len(info.get("training_frames", ())))
                if info.get("preview_is_holdout") and isinstance(info.get("preview_psnr"), (int, float)):
                    note += "\n" + tr("PSNR контрольного кадра · {0:.2f} дБ", info["preview_psnr"])
                return note
            return tr("Гауссиан · {0:,}", info["gaussians"])
        return ""

    def _camera_jump(self, gap):
        value = self.diagnostics[1]
        if not isinstance(value, Camera):
            return
        if gap and value.tracking_gaps:
            indices = value.tracking_gaps
            self.seek_requested.emit(next((i for i in indices if i > self._index), indices[0]))
        elif not gap and value.highest_error_frame is not None:
            self.seek_requested.emit(value.highest_error_frame)

    def _pin_selected(self):
        if self.pin_button.menu() is None:
            self.pin(self.canvas.selected_id)

    def _preview_node(self, ident):
        target = self.result_preview(ident)
        if target is not None:
            self.cancel_planar_edit(refresh=False)
            self.pin(*target, reveal=True)

    def result_preview(self, ident):
        node = self.graph.node(ident)
        definition = CATALOG[node.kind]
        if definition.spec.outputs:
            outputs = tuple(port.key for port in definition.spec.outputs)
            if self._pinned == ident and self._pinned_output in outputs:
                return ident, self._pinned_output
            return ident, outputs[0]
        if definition.output:
            fallback = None
            for port in definition.spec.inputs:
                link = self.graph.source(ident, port.key)
                if link is None:
                    continue
                output = link.source, link.output
                source = self.graph.node(link.source)
                if _output_type(self.graph, source, link.output) in ("splats", "mesh"):
                    return output
                if fallback is None:
                    fallback = output
            return fallback
        return None

    def present_result(self, ident, output, value):
        self.pin(ident, output, reveal=True)
        clip = value if isinstance(value, Clip) else getattr(value, "clip", None)
        if clip is None and isinstance(value, (Mesh, Splats)) and value.camera is not None:
            clip = value.camera.clip
        if clip is not None and clip.project.frames:
            first, last = clip.project.tracking_range
            if not first <= self._index <= last:
                self.seek_requested.emit(first)

    def pin(self, ident, output=None, *, reveal=False, lock=True):
        node = _node(self.graph, ident)
        if node is None or CATALOG[node.kind].output:
            return
        spec = SPECS[node.kind]
        port = spec.outputs[0] if output is None else next((p for p in spec.outputs if p.key == output), None)
        if port is None:
            return
        self._pinned, self._pinned_output = ident, port.key
        self._preview_locked = lock
        self._result_scene_mode = None
        if port.type in SCENE_TYPES:
            if reveal:
                scene_mode = "points" if port.type == "camera" else port.type
                self._result_scene_mode = (ident, port.key, scene_mode)
                if port.type == "camera" and self._shot_mode == "image":
                    self._plate_display = "image"
            force_scene = port.type == "mesh" or reveal and port.type == "splats"
            if self._shot_mode != "split_scene" and (force_scene or not CATALOG[node.kind].auto_preview):
                self._shot_mode = "scene"
        else:
            self._plate_display = {"tracks": "image", "tracking_mask": "matte"}.get(port.type, port.type)
            if self._plate_display not in PLATE_DISPLAYS:
                self._plate_display = "image"
            if self._shot_mode == "scene":
                self._shot_mode = "image"
        self._sync_preview_mode()
        self._show_inspector()

    def _queue_preview(self):
        if self._closed:
            return
        if self.planar_editing:
            self._desired = None
            return
        if self._thumbnails is not None:
            self._thumbnails.schedule()
        if self.active and self.inline_visible:
            self._desired = None
            self.inline_frame_changed.emit(self._index, self._playing)
            return
        if not self.active or self._context is None or self._renderer is None:
            return
        max_side = self._preview_size()
        selected = _node(self.graph, self.canvas.selected_id)
        selected_id = selected.id if selected else None
        key = self.graph.evaluation_token, self._pinned, self._pinned_output, selected_id
        if self._request_context is None or self._request_context[0] != key:
            range_id = selected.id if selected and selected.kind == "z_range" else None
            preview_selection = selected_id if self._pinned is None else None
            depth = _depth_output(self.graph, self._pinned, self._pinned_output) or _depth_output(self.graph, preview_selection)
            if depth is None:
                depth = next(iter(_preview_outputs(self.graph, None, None, ("depth",))), None)
            selected_port = self._pinned_output if selected_id == self._pinned else None
            inspect = selected_id if selected and _output_type(self.graph, selected, selected_port) in DIAGNOSTIC_TYPES else None
            scene_nodes = _preview_outputs(self.graph, self._pinned, preview_selection, SCENE_TYPES, self._pinned_output)
            matte_nodes = _preview_outputs(self.graph, self._pinned, preview_selection, MATTE_TYPES, self._pinned_output)
            self._request_context = key, range_id, depth or (None, None), inspect, scene_nodes, matte_nodes
        _, range_id, (depth_id, depth_port), inspect, scene_nodes, matte_nodes = self._request_context
        if self._shot_mode != "scene" and self._plate_display in ("image", "matte"):
            self._renderer.plates.prepare(self._index, max_side, self._direction, self._loop,
                                          bounds=self._playback_bounds)
        self._desired = PreviewRequest(self._renderer, self.graph, self._index, self._pinned, range_id, depth_id,
                                       self._mode, max_side, inspect, scene_nodes, self._pinned_output, depth_port,
                                       self._plate_display, matte_nodes)
        self._start_preview()

    def _preview_size(self):
        extent = max(self.plate.decode_canvas_size()) * self.plate.devicePixelRatioF()
        if self._playing or self._scrubbing:
            return PROXY_EDGE
        limit = PROXY_EDGE if self.plate._manual_scale is None else 1920
        return min(limit, max(320, ((round(extent) + 63) // 64) * 64))

    def playback_ready(self):
        if self.inline_visible:
            return self.inline_workbench.playback_ready(self._index)
        if self._renderer is None or self._shot_mode == "scene" or self._plate_display != "image":
            return True
        plates = self._renderer.plates
        plates.prepare(self._index, PROXY_EDGE, self._direction, self._loop, bounds=self._playback_bounds)
        return plates.ready(self._index, PROXY_EDGE, self._direction, self._loop, bounds=self._playback_bounds)

    def _following_scene(self):
        view = self._preview_3d
        return bool(view is not None and view.isVisible() and view.follow_button.isChecked()
                    and self._mode in ("scene", "split_scene") and self._desired is not None)

    def waiting_for_scene_frame(self):
        return self._following_scene() and (self._future is not None or self._pending_scene_frame is not None
                                            or self._preview_3d.waiting_for_shot())

    def prepare_next_scene_frame(self):
        camera = _scene_camera(self._scene_key)
        if not self._following_scene() or camera is None or not self._direction:
            return
        first, last = self._playback_bounds or camera.clip.project.tracking_range
        index = self._index + self._direction
        if self._loop:
            index = first + (index - first) % (last - first + 1)
        if first <= index <= last:
            frame, lens = _camera_frame(camera, index)
            if frame and lens and frame.get("world_from_camera") is not None:
                self._preview_3d.prepare_next_shot(frame, lens)

    def _render_request(self, request):
        return _render_workflow(request)

    def _present(self, request, result):
        if self.planar_editing or self.inline_visible or self.plate.live_frame is not None:
            return
        self._pending_scene_frame = None
        self._layout_viewport(request.mode)
        if request.mode in ("scene", "split_scene"):
            self._present_3d(request, getattr(result, "spatial", None))
            if self._preview_3d.waiting_for_shot():
                # Keep the plate and its camera pose on the same displayed frame.
                self._pending_scene_frame = request, result
                return
        self._present_frame(request, result)

    def _scene_frame_presented(self, index):
        pending = self._pending_scene_frame
        if pending is None or index not in (-1, pending[0].index):
            return
        self._pending_scene_frame = None
        request, result = pending
        wanted = self._desired
        if self.active and wanted is not None and request == replace(wanted, index=request.index):
            self._present_frame(request, result)

    def _scene_follow_changed(self, checked):
        if not checked:
            self._scene_frame_presented(-1)

    def _present_frame(self, request, result):
        if self.planar_editing or self.inline_visible or self.plate.live_frame is not None:
            return
        camera = getattr(result, "camera", None)
        frame, lens = _camera_frame(camera, request.index)
        self.graph_frame = frame
        inspected = getattr(result, "diagnostics", None)
        if request.inspect_node != self.diagnostics[0] or inspected is not self.diagnostics[1]:
            self.diagnostics = (request.inspect_node, inspected)
            self._show_inspector()
        if request.mode != "scene":
            self.plate.user_points = getattr(result, "points", ())
            self.plate.show_tracks = frame is not None and request.plate_display in (None, "image")
            size = getattr(result, "source_size", None) or (self.project.image_size if self.project.frames else (1, 1))
            self.plate.set_content(result.image, None, frame, lens, set(), size)
            if result.alpha is not None or not self.plate.matte_layer.isNull():
                self.plate.set_object_matte(result.alpha, ())
        self._set_preview_note(self._load_error or result.note)
        self._source_thumbnail = result.depth_thumb
        if result.depth_status != self._depth_status:
            self._depth_status = result.depth_status
            self._show_inspector()
        elif request.range_node:
            self._show_depth_thumb()
        self._present_quality(getattr(result, "quality_camera", None))
        self.frame_presented.emit(request.index)

    def _layout_viewport(self, mode):
        if self.planar_editing:
            mode = "image"
        self._in_preview_stack(self._preview_pair)
        if mode not in SHOT_MODES:
            mode = "image"
        if mode == self._preview_layout:
            return
        self._preview_layout = mode
        self._pending_scene_frame = None
        show_scene = mode in ("scene", "split_scene")
        if show_scene and self._preview_3d is None:
            self._preview_3d = SceneViewport()
            self._preview_3d.shot_presented.connect(self._scene_frame_presented)
            self._preview_3d.follow_button.toggled.connect(self._scene_follow_changed)
            self._setup_scene_controls(self._preview_3d)
            self._preview_pair.addWidget(self._preview_3d)
            self._preview_pair.bind_scene(self._preview_3d)
        self._preview_pair.shot_pane.setVisible(mode != "scene")
        if self._preview_3d is not None:
            self._preview_3d.set_compact_controls(mode == "split_scene")
            self._preview_3d.setVisible(show_scene)
        self._preview_pair.set_comparison(mode == "split_scene", self.plate)

    def show_live_plate(self):
        self._layout_viewport("image")

    def _in_preview_stack(self, widget):
        if self.preview_stack.indexOf(widget) < 0:
            self.preview_stack.addWidget(widget)
        self.preview_stack.setCurrentWidget(widget)

    def _present_quality(self, camera):
        project = self.project
        self.error_timeline.setVisible(bool(project and project.frames))
        key = (id(project), id(camera), project.tracking_range if project else None)
        if key != self._quality_key:
            self._quality_key = key
            frames = project.frames.copy() if project else []
            bounds = project.tracking_range if frames else None
            if camera is not None:
                bounds = camera.solution.get("tracking_range", camera.clip.project.tracking_range)
                for offset, frame in enumerate(camera.solution.get("frames", ()), bounds[0]):
                    index = frame.get("plate_index", offset)
                    if 0 <= index < len(frames):
                        frames[index] = frame
            self.error_timeline.set_frames(frames)
            self.error_timeline.set_tracking_range(bounds)

    def _present_3d(self, request, value):
        view = self._preview_3d
        camera = _scene_camera(value)
        result_mode = None
        if self._result_scene_mode is not None:
            target, output, mode = self._result_scene_mode
            if (target, output) == (request.target, request.target_output):
                result_mode = mode
        if value is not self._scene_key:
            self._scene_key = value
            if isinstance(value, Mesh):
                registration = value.info.get("scene_alignment")
                inverse = np.linalg.inv(registration["tracking_to_scene"]) if registration else None
                view.set_scene(camera.solution, value.splats.path, mesh=value.path, mesh_to_tracking=inverse)
            else:
                ply = value.path if isinstance(value, Splats) else None
                view.set_scene(camera.solution if camera else None, ply)
                if self._scene_display is not None and result_mode is None:
                    view.set_mode(self._scene_display)
            view.set_alignment(camera.alignment if camera else None)
            alignment = camera.alignment if camera else None
            shapes = [(cube.id, cube.tracking_points(alignment), cube.handle_length, cube.edges)
                      for cube in camera.cubes] if camera else []
            for canvas in view.canvases.values():
                canvas.cube_overlay.set_shapes(shapes, None)
        if result_mode is not None and value is not None:
            self._applying_result_scene_mode = True
            try:
                view.set_mode(result_mode)
            finally:
                self._applying_result_scene_mode = False
        view.set_shot_frame(*_camera_frame(camera, request.index))

    def preview_futures(self):
        futures = super().preview_futures()
        pending = self._thumbnails._pending if self._thumbnails is not None else None
        if pending is not None:
            futures += (pending[0],)
        if self._renderer is not None:
            futures += self._renderer.plates.pending_futures()
        return futures

    def shutdown(self):
        self._thumbnails.shutdown()
        if self._preview_3d is not None:
            self._preview_3d.shutdown()
        super().shutdown()
        self._decode_pool.shutdown(wait=False, cancel_futures=True)
