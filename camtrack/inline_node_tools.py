"""Use the existing shot editing tools inside the selected node's workspace."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
from PySide6.QtCore import QObject, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QSpinBox, QTabWidget, QVBoxLayout, QWidget

from .graph_runtime import GraphRunner
from .graph_shot import edit_project
from .gui import ShotEditingTools, button, checked, combo, label, pixel
from .i18n import error_text, tr
from .interface import static_text_bindings
from .job_preview import JobNode
from .matte import load_mattes, matte_root
from .matte_edit import load_edits
from .node_catalog import CATALOG
from .nodes.matte import matte_backend, matte_recipe, save_take_recipe, take_matches_recipe
from .playback import preview_size, read_preview_plate
from .point_tracks import load_point_tracks
from .scene_cubes import load_cubes
from .shot_scene_splitter import ShotSceneSplitter
from .viewer import PlateView
from .viewport import SceneViewport


def inline_key(graph, node):
    """Use incoming values as the context, independent of positions and local controls."""
    pending = [node.id]
    visited = {}
    while pending:
        ident = pending.pop()
        if ident in visited:
            continue
        source = graph.node(ident)
        wires = tuple((port.key, link.source, link.output) for port in CATALOG[source.kind].spec.inputs
                      if (link := graph.source(ident, port.key)) is not None)
        visited[ident] = (source.kind, tuple(source.params.items()) if ident != node.id else (), wires)
        pending.extend(upstream for _input, upstream, _output in wires)
    return tuple(sorted(visited.items()))


def resolve_inline(context, node, kind, index, max_side, plates):
    runner = GraphRunner(context)
    if kind in ("align_scene", "primitives"):
        camera = runner.input(node.id, "camera")
        clip = camera.clip
    else:
        clip = runner.input(node.id, "image")
        camera = runner.input(node.id, "camera") if kind == "tracking_mask" else clip.camera
    project = edit_project(context, node, clip, camera, create=True)
    if plates is not None and plates.project.frames_dir == project.frames_dir:
        image = plates.image(index, max_side)
    else:
        source = clip.project
        image = read_preview_plate(source.frame_path(index), preview_size(source.image_size, max_side),
                                   source_size=source.image_size, proxies=source.subdir("work") / "playback-v1")
    return clip, camera, project, index, image


class InlinePreview(QTabWidget):
    """Keep the shot zoom and reuse the native viewers when changing tools in a project."""

    def __init__(self, owner):
        super().__init__(owner, objectName="viewTabs")
        self.tabBar().hide()
        self.plate = PlateView()
        self.plate_page = self._page(self.plate)
        self.scene = None
        self.source = None
        self._static_text = static_text_bindings(self)

    def refresh_language(self):
        for setter, source in self._static_text:
            setter(tr(source))
        if self.scene is not None:
            self.scene.refresh_language()
            self.split.refresh_language()

    def _page(self, view):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(view)
        self.addTab(page, "")
        return page

    def scene_view(self):
        if self.scene is None:
            self.scene = SceneViewport()
            self.scene_page = self._page(self.scene)
            self.split = ShotSceneSplitter()
            self.split.bind_scene(self.scene)
            self.addTab(self.split, "")
            self.currentChanged.connect(self._layout_scene)
        return self.scene

    def _layout_scene(self, index):
        if index == 2:
            self.split.mount_shot(self.plate)
            self.split.addWidget(self.scene)
            self.scene.show()
        else:
            for pane, page in ((self.plate, self.plate_page), (self.scene, self.scene_page)):
                page.layout().addWidget(pane)
                pane.show()
        self.scene.set_compact_controls(index == 2)
        self.split.set_comparison(index == 2, self.plate)

    def park(self, owner):
        self.hide()
        self.setParent(owner)
        self.setCurrentIndex(0)
        if self.scene is not None:
            self.scene.set_scene(None, None)
        plate = self.plate
        plate.set_matte_tools(False, "points", 24, None, 12)
        plate.set_object_matte(None, ())
        plate.user_points, plate.user_point_radius, plate.spatial_observations = [], None, ()
        plate.pick_reference, plate.reference_marks, plate.alignment = False, {}, None
        plate.grid_center, plate.grid_radius = np.zeros(3), 1.
        plate.cube_overlay.set_shapes((), None)
        plate.live_frame, plate.mode, plate.brush_radius = None, "inspect", 32
        plate.show_tracks = plate.show_mask = True
        plate.hand.setChecked(False)
        plate.set_content(QImage(), None, None, None, set(), plate.source_size)
        plate._sync_cursor()

    def shutdown(self):
        if self.scene is not None:
            self.scene.shutdown()
        self.deleteLater()


class InlineWorkbench(ShotEditingTools, QWidget):
    """Mount the active editing tool on the graph transport and shared footage decoder."""

    frame_presented = Signal(int)

    def __init__(self, owner, context, node, kind, clip, camera, project, index, image):
        super().__init__(owner)
        self.hide()
        self.owner = owner
        self.project = project
        self._clip_project = clip.project
        self._preview_project = context.project if project.frames_dir == context.project.frames_dir else clip.project
        self.node_id = node.id
        self.kind = kind
        if kind == "matte":
            self._matte_backend = matte_backend(node)
            self._matte_recipe = matte_recipe(node)
            self._matte_take_key = self._matte_take_valid = None
        self.ready = self.syncing = self.local_job = False
        self.threads = self._live_previous_view = None
        self._displayed_index = None
        self._transport_direction = self.play_direction = 0
        self._transport_scrub = False
        self._replaying_edit = False
        workspace = project.data.get("workspace")
        self._clip_workspace = workspace if isinstance(workspace, dict) else {}
        self._shot_controls = {}
        self._plate_pool, self._split_frames = owner._plate_pool, owner._split_frames
        self.slider, self.loop_button = owner.slider, owner.loop_button
        self._plate_retry = QTimer(self, singleShot=True, interval=6)
        self._plate_retry.timeout.connect(self._redisplay)
        self.image_cache = OrderedDict(((index, image),))
        self.preferences = owner.preferences
        self.solution = camera.solution if camera else None
        self.points = {p["id"]: p for p in self.solution.get("points", ())} if camera else {}
        self.alignment = camera.alignment if camera else None
        self.cubes = load_cubes(project.data, self.points) if camera else []
        self._cube_drag = self.selected_cube = self.external_scene = None
        self._cubes_external = False
        self.user_tracks, self.spatial_observations, self.spatial_fits = {}, {}, {}
        self.user_landmarks = []
        self.selected_user_track = None
        self.matte_panel = self.point_panel = self.cube_panel = self.scene_panel = None
        self.scene_view = self.mode = None
        self._view_connections = []
        self.preview = None
        try:
            self._mount(node)
        except Exception:
            self.dispose()
            raise

    def _mount(self, node):
        self._build_preview(self.kind in ("align_scene", "primitives"))
        self.tool_panel = self._build_tool()
        self.tool_panel.setParent(self)
        title = self.tool_panel.layout().itemAt(0).widget()
        if isinstance(title, QLabel) and title.objectName() == "metric":
            title.hide()
        self.static_text = static_text_bindings(self.tool_panel)
        if self.kind == "matte":
            self.matte_panel.set_objects(self.object_mattes, None)
        elif self.kind == "tracks":
            self._update_spatial_points()
        self._restore_controls(self._clip_workspace.get("controls"))
        self.refresh_appearance()
        self._load_alignment()
        if self.scene_view is not None:
            self.scene_view.set_scene(self.solution, None)
            self.view_tabs.setCurrentIndex(2)
        self.sync_parameters(node)
        if self.kind == "matte":
            for signal in (self.matte_panel.objects.currentIndexChanged, self.matte_panel.refine.toggled,
                           self.matte_panel.edge_width.valueChanged):
                signal.connect(self._publish_parameters)
        project = self.project
        history_key = (node.kind, project.directory, project.data.get("graph_source"),
                       project.data.get("graph_scene_key"), project.tracking_range)
        self._undo, self._redo = self.owner._history_for_node(node.id, history_key)
        self.ready = True
        self._refresh()
        self._show_frame(self.slider.value())

    preview_mode = False

    def _bind_view(self, signal, slot):
        self._view_connections.append(signal.connect(slot))

    def _build_preview(self, spatial):
        if self.owner._inline_preview is None:
            self.owner._inline_preview = InlinePreview(self.owner)
        self.preview = self.view_tabs = self.owner._inline_preview
        self.preview.setParent(self)
        self.plate = self.preview.plate
        source = self.project.frames_dir, self.project.image_size
        if self.preview.source != source:
            self.plate.reset_navigation()
            self.preview.source = source
        self._bind_view(self.plate.open_requested, self.owner._open)
        self._bind_view(self.plate.import_requested, self.owner._import)
        self._bind_view(self.plate.video_dropped, self.owner._import_dropped)
        self._bind_view(self.plate.resized, self._preview_resized)
        self._bind_view(self.plate.zoom_changed, self._preview_resized)
        self.plate.show_grid = self.preferences.flag("ground_grid")
        style = self._preview_project.data.get("point_style") or {}
        self.plate.set_point_style(style.get("size_px", 5), style.get("shape", "circle"))
        if self.points:
            points = list(self.points.values())
            low, high = np.percentile([p["xyz"] for p in points[::max(1, len(points) // 1024)]], (3, 97), axis=0)
            self.plate.grid_center = (low + high) / 2
            self.plate.grid_radius = max(1e-4, np.linalg.norm(high - low) / 2)
        if spatial:
            self.scene_view = self.preview.scene_view()
            self.scene_view.set_point_style(self.plate.point_size, self.plate.point_shape)
            self.scene_view.follow_button.setChecked(True)
            self.scene_view.quad_button.setChecked(self.preferences.flag("quad_view"))
            self.scene_view.grid_button.setChecked(self.plate.show_grid)
            self._bind_view(self.scene_view.grid_button.toggled, self._set_grid)
            self._bind_view(self.scene_view.shot_presented, self._scene_frame_ready)
            self._bind_view(self.scene_view.follow_button.toggled, self._redisplay)
            self._bind_view(self.view_tabs.currentChanged, self._redisplay)

    def _set_grid(self, enabled):
        self.plate.show_grid = enabled
        self.plate.update()
        self.preferences.save("ground_grid", enabled)

    def _build_tool(self):
        if self.kind == "matte":
            self.object_mattes = load_mattes(self.project)
            self.matte_adjustments = load_edits(matte_root(self.project))
            self.matte_draft = self._matte_overlay_key = self._matte_processor_key = self._matte_processor = None
            panel = self._matte_panel()
            panel.export.hide()
            self._bind_view(self.plate.matte_point, self._place_matte_point)
            self._bind_view(self.plate.matte_prompt_stroke, self._place_matte_stroke)
            self._bind_view(self.plate.matte_stroke, self._paint_matte_stroke)
            return panel
        if self.kind == "tracks":
            panel = self._point_track_panel()
            panel.export.hide()
            self.user_tracks = load_point_tracks(self.project.data.get("point_tracks"),
                                                len(self.project.frames), self.project.image_size)
            self.selected_user_track = next(iter(self.user_tracks), None)
            self._bind_view(self.plate.point_placed, self._place_user_point)
            self._bind_view(self.plate.point_selected, self._select_user_point)
            return panel
        self._bind_view(self.plate.track_chosen, self._select_track)
        if self.kind == "tracking_mask":
            panel = QWidget()
            layout = QVBoxLayout(panel)
            layout.setContentsMargins(0, 0, 0, 0)
            form = QFormLayout()
            self.mode = combo((("Просмотр", "inspect"), ("Рисовать маску", "mask"),
                               ("Стирать маску", "erase"), ("Исключить трек", "exclude")))
            self.mode.model().item(3).setEnabled(self.solution is not None)
            self.mode.setCurrentIndex(1)
            self.plate.mode = "mask"
            self.mode.currentIndexChanged.connect(self._mode_changed)
            self.brush = QSpinBox(minimum=2, maximum=350, value=32, suffix=" px")
            self.brush.setToolTip("Радиус кисти в исходных пикселях")
            self.brush.valueChanged.connect(self._set_brush)
            form.addRow("Режим", self.mode)
            form.addRow("Радиус кисти", self.brush)
            layout.addLayout(form)
            overlays = QHBoxLayout()
            self.tracks_visible, self.mask_visible = checked("Точки"), checked("Маска")
            self.tracks_visible.toggled.connect(self._set_tracks_visible)
            self.mask_visible.toggled.connect(self._set_mask_visible)
            overlays.addWidget(self.tracks_visible)
            overlays.addWidget(self.mask_visible)
            overlays.addStretch()
            layout.addLayout(overlays)
            self.clear_mask_button = button("Очистить маску кадра", self._clear_mask)
            self.clear_exclusions_button = button("Сбросить исключения треков", self._clear_exclusions)
            self.gap_button = button("Следующий пропуск", self._next_gap)
            self.peak_button = button("Кадр с наибольшей P95", self._largest_error)
            self.coverage, self.metrics = label("", "metric"), label("", "muted", wrap=True)
            self._bind_view(self.plate.mask_edited, self._save_mask)
            self._shot_controls = dict(brush=self.brush, tracks_visible=self.tracks_visible, mask_visible=self.mask_visible)
            for control in (self.clear_mask_button, self.clear_exclusions_button, self.coverage, self.metrics,
                            self.gap_button, self.peak_button):
                layout.addWidget(control)
            return panel
        if self.kind == "align_scene":
            return self._create_alignment_panel()
        self._bind_view(self.plate.cube_chosen, self._pick_cube)
        self._bind_view(self.plate.cube_moved, self._move_cube)
        for canvas in self.scene_view.canvases.values():
            self._bind_view(canvas.cube_chosen, self._pick_cube)
            self._bind_view(canvas.cube_moved, self._move_cube)
        return self._create_cube_panel()

    @property
    def shot_view_mode(self):
        return ("image", "scene", "split_scene")[self.view_tabs.currentIndex()]

    def choose_preview_mode(self, mode):
        if mode != "image" and self.kind not in ("align_scene", "primitives"):
            return False
        self.view_tabs.setCurrentIndex(("image", "scene", "split_scene").index(mode))
        return True

    def sync_parameters(self, node):
        if self.kind != "matte":
            return
        backend, recipe = matte_backend(node), matte_recipe(node)
        if backend and recipe != self._matte_recipe:
            self.matte_draft = self._matte_overlay_key = None
            self._clear_matte_reads()
        self._matte_backend, self._matte_recipe = backend, recipe
        panel = self.matte_panel
        with QSignalBlocker(panel.objects), QSignalBlocker(panel.refine), QSignalBlocker(panel.edge_width):
            ident = node.params["object_id"]
            if not ident and self.object_mattes:
                ident = next(iter(self._ready_mattes()), self.object_mattes[0]).id
            panel.objects.setCurrentIndex(panel.objects.findData(ident) if ident else -1)
            panel.refine.setChecked(node.params["refine"])
            panel.edge_width.setValue(node.params["edge_width"])
        self._refresh_matte()

    def _matte_backend_options(self):
        return self._matte_backend

    def _matte_take_current(self, obj):
        if not self._matte_backend:
            return True
        if obj.take is None:
            return False
        key = obj.id, obj.take.id, tuple(self._matte_recipe.items())
        if key != self._matte_take_key:
            self._matte_take_valid = take_matches_recipe(matte_root(self.project), obj, self._matte_recipe)
            self._matte_take_key = key
        return self._matte_take_valid

    def reload_matte(self, node):
        if self.kind == "matte":
            self.object_mattes = load_mattes(self.project)
            self.matte_adjustments = load_edits(matte_root(self.project))
            self.matte_panel.set_objects(self.object_mattes, node.params["object_id"])
            self.matte_draft = self._matte_overlay_key = None
            self.sync_parameters(node)

    def _matte_parameters(self):
        panel = self.matte_panel
        return {"object_id": panel.objects.currentData() or "", "refine": panel.refine.isChecked(),
                "edge_width": panel.edge_width.value()}

    def _publish_parameters(self, *_):
        if self.ready:
            self.owner._inline_parameters(self, self._matte_parameters(), record=True)

    def _restore_parameters(self, parameters):
        return self.owner._inline_parameters(self, parameters)

    def _push_edit(self, entry):
        super()._push_edit(entry)
        if self.ready:
            if self.kind == "matte":
                self.owner._inline_parameters(self, self._matte_parameters())
            self.owner._inline_changed(self)

    def _refresh_history_actions(self):
        if self.ready:
            self.owner._refresh_history_actions()

    def _inspect_plate(self):
        if self.mode is not None:
            self.mode.setCurrentIndex(0)

    def _show_cube_controls(self):
        self.cube_panel.setFocus()

    def _tool_visible(self, kind):
        return self.kind == kind

    def _refresh_user_points(self):
        if self.point_panel is not None:
            super()._refresh_user_points()

    def sync_frame(self, index, playing=False):
        if not self.ready or self.local_job:
            return
        in_motion = bool(self._transport_direction or self._transport_scrub)
        self._transport_direction = self.owner.play_direction if playing else 0
        self._transport_scrub = self.owner.slider.isSliderDown()
        settled = in_motion and not (self._transport_direction or self._transport_scrub)
        started = not in_motion and bool(self._transport_direction)
        self.syncing = True
        try:
            if playing:
                self._leave_reference_pick()
                self._cancel_point_placement()
            if index != self._displayed_index or started or settled:
                self._show_frame(index)
        finally:
            self.syncing = False

    def _seek(self, index):
        self.owner._seek(index)

    def _show_frame(self, index):
        if self.ready and self.plate.live_frame is None:
            self._show_shot_frame(index)

    def _redisplay(self, *_):
        self._show_frame(self.slider.value())

    def _scene_frame_ready(self, index):
        if index < 0 or index == self.slider.value() and index != self._displayed_index:
            self._redisplay()

    def _preview_resized(self):
        if self.ready:
            self._plate_retry.start(50)

    def _playback_bounds(self):
        return self.owner._playback_bounds()

    def playback_ready(self, index):
        wanted = self._prime_split(index)
        return all(self._split_frames.image(frame) is not None for frame in wanted[:3])

    def _display_plate(self, index, frame, camera, image=None):
        self._set_editable_plate(index, frame, camera, image)
        if self.matte_panel is not None:
            self._refresh_matte()
        elif self.kind == "tracking_mask":
            self.clear_mask_button.setEnabled(self.threads is None and self.plate.mask is not None)
        else:
            self._refresh_user_points()
        if self.ready:
            self.frame_presented.emit(index)

    def _pause_play(self):
        if self.ready and not self.syncing:
            if self.owner.play_direction:
                self.owner._pause_play()
            editor = self.owner.node_editor
            if editor.inline_workbench is self and not editor.inline_visible:
                editor.set_inline_preview(True)

    def _start(self, title, work, completed, *, live=False):
        if not self.ready or self.threads or self.owner.threads:
            return
        self._leave_reference_pick()
        self._cancel_point_placement()
        self._pause_play()
        self._inspect_plate()
        self.owner.node_editor.set_inline_preview(True)
        self.local_job = True
        recipe = self._matte_recipe if title == "Рассчитать матте по диапазону" else None
        node = self.owner.node_editor.graph.node(self.node_id)

        def run(progress, cancel):
            progress(JobNode(node.id, node.kind))
            return work(progress, cancel)

        def finish(result):
            if recipe is not None:
                save_take_recipe(matte_root(self.project), result, recipe)
            completed(result)
            self.owner._inline_changed(self)

        self.owner._start(title, run, finish, live=live, job_kind=node.kind)
        self.threads = self.owner.threads
        self._refresh()

    def end_job(self):
        self.threads = None
        self.local_job = False
        self._refresh()

    def refresh_appearance(self):
        self.preview.refresh_language()
        for setter, source in self.static_text:
            setter(tr(source))
        self.plate.refresh_icons()
        if self.scene_view is not None:
            self.scene_view.refresh_theme()
        if self.scene_panel is not None:
            self.scene_panel.refresh_text()
        if self.cube_panel is not None:
            self.cube_panel.show_cubes(self.cubes, self.selected_cube, self.alignment)
        if self.point_panel is not None:
            self.point_panel.update_tracks(self.user_tracks, self.selected_user_track)
            self._show_spatial_status()
        self._refresh()
        self.plate.update()

    def _refresh(self):
        self.plate.allow_import = not (self.local_job or self.owner.threads)
        self.tool_panel.setEnabled(not self.local_job)
        if self.kind == "matte":
            self._refresh_matte()
        elif self.kind == "tracks":
            self._refresh_user_points()
        elif self.kind == "tracking_mask":
            self.brush.setEnabled(self.plate.mode in ("mask", "erase"))
            self.clear_mask_button.setEnabled(self._displayed_index is not None and self.plate.mask is not None)
            self.clear_exclusions_button.setEnabled(bool(self.project.data.get("ignored_tracks")
                                                       or self.project.data.get("excluded_observations")))
            self.coverage.setVisible(self.solution is not None)
            self.metrics.setVisible(self.solution is not None)
            self.gap_button.setVisible(self.solution is not None)
            self.peak_button.setVisible(self.solution is not None)
            if self.solution is not None:
                stats = self.solution.get("summary", {})
                self.coverage.setText(tr("{0}{1}/{2} кадров решено", "", stats.get("registered_frames", 0),
                                         stats.get("total_frames", len(self.solution["frames"]))))
                self.metrics.setText(tr("{0}Точек {1}   ·   Медиана {2}   ·   P95 {3}",
                                        "", len(self.points), pixel(stats.get("median_error_px")),
                                        pixel(stats.get("p95_error_px"))))
                self.gap_button.setEnabled(any(f.get("world_from_camera") is None for f in self.solution["frames"]))
                self.peak_button.setEnabled(any(f.get("p95_error_px") is not None for f in self.solution["frames"]))

    def _apply_live_frame(self, image, packet):
        if self._live_previous_view is None:
            self._live_previous_view = self.view_tabs.currentIndex()
            self.view_tabs.setCurrentIndex(0)
        self.plate.live_frame = image, packet
        self.plate._layout_chrome()
        self.plate.update()

    def _clear_live(self):
        previous, self._live_previous_view = self._live_previous_view, None
        self.plate.live_frame = None
        self.plate._layout_chrome()
        if previous is not None:
            self.view_tabs.setCurrentIndex(previous)
            self._redisplay()

    def _message(self, message):
        if self.ready:
            self.owner._message(message)

    def _problem(self, message):
        self.owner._problem(message)

    def save_workspace(self) -> bool:
        saved = self._clip_workspace.get("controls")
        controls = {**(saved if isinstance(saved, dict) else {}), **self._control_values()}
        state = {**self._clip_workspace, "controls": controls, "frame": self.slider.value()}
        try:
            if self.project.data.get("workspace") != state:
                self.project.save(workspace=state)
                self._clip_workspace = state
        except (OSError, ValueError) as exc:
            self._problem(error_text(exc))
            return False
        return True

    def dispose(self):
        self.ready = False
        self._plate_retry.stop()
        if self.matte_panel is not None and hasattr(self, "_matte_read_timer"):
            self._clear_matte_reads()
        for connection in self._view_connections:
            QObject.disconnect(connection)
        self._view_connections.clear()
        if self.preview is not None:
            self.preview.park(self.owner)
        self.deleteLater()
