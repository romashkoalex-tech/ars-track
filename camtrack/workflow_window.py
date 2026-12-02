"""Run the shot in a single graph workspace and edit interactive nodes in context."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl, Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QMenu, QSpinBox,
    QToolButton, QWidget,
)

from .graph_frames import plate_stream
from .graph_runtime import GraphRunner
from .graph_types import Context
from .gui import FPS_CHOICES, MainWindow, unique_folder
from .i18n import Message, error_text, tr
from .inline_node_tools import InlineWorkbench, inline_key, resolve_inline
from .job_preview import JobNode
from .local_tools import find_ffmpeg, find_ffprobe
from .new_project import NewProjectDialog
from .node_catalog import CATALOG
from .node_editor import _image
from .node_graph import Graph, Node, SPECS, save_graph
from .node_module_menu import NodeModuleMenu
from .nodes.reconstruct_mesh import export_mesh
from .project import import_video
from .viewport_controls import CenteredPlayback
from .workflow_editor import WorkflowEditor


class WorkflowWindow(MainWindow):
    """At launch and after opening a project, the graph is always the workspace."""

    def _make_node_editor(self):
        return WorkflowEditor()

    def _build(self):
        self._node_module_menu = NodeModuleMenu(self)
        super()._build()
        self.open_button.hide()
        self.import_button.hide()
        self._node_module_menu.add_actions()
        self._inline_key = None
        self._inline_has_focus = False
        self._inline_histories = {}
        self._inline_preview = None
        self._transport_live = False
        self._inline_timer = QTimer(self, singleShot=True)
        self._inline_timer.timeout.connect(self._sync_inline)
        self.workspace_navigation.hide()
        self.tabs.setCurrentWidget(self.nodes_tab)
        editor = self.node_editor
        editor.mount_timeline(self.slider)
        self.playback_range_button = self._with_icon(QToolButton(objectName="previewTool"), "play-range", size=16)
        self.playback_range_button.setFixedSize(30, 27)
        self.playback_range_button.setCheckable(True)
        self.playback_range_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu("Диапазон воспроизведения", self.playback_range_button)
        menu.addAction("Задать границы…", self._edit_playback_range)
        menu.addAction("Начало по текущему кадру", self._set_playback_start)
        menu.addAction("Конец по текущему кадру", self._set_playback_end)
        menu.addSeparator()
        self.reset_playback_range = menu.addAction("Сбросить границы воспроизведения", lambda: self._set_playback_range(None))
        self.playback_range_button.setMenu(menu)
        caption = QWidget()
        details = QHBoxLayout(caption)
        details.setContentsMargins(0, 0, 0, 0)
        details.setSpacing(6)
        details.addWidget(self.playback_range_button)
        details.addWidget(self.frame_text)
        self.playback_panel = CenteredPlayback(
            self.transport, (self.back, self.reverse_play, self.pause_button, self.stop_button,
                             self.play, self.forward, self.loop_button), caption)
        self.transport.layout().addWidget(self.playback_panel, 1)
        editor.run_requested.connect(self._run_workflow_node)
        editor.planar_picker_requested.connect(self._open_planar_picker)
        editor.planar_applied.connect(lambda frame: self._message(
            Message("Углы плоскости заданы · кадр {0}. Запустите ноду для трекинга.", frame)))
        editor.mesh_export_requested.connect(lambda ident: self._run_workflow_node(ident, save_mesh=True))
        editor.inline_context_changed.connect(self._schedule_inline)
        editor.inline_frame_changed.connect(self._sync_inline_frame)
        editor.import_requested.connect(self._import_for_node)
        editor.open_output_requested.connect(self._open_workflow_output)
        editor.seek_requested.connect(self._seek)
        self.undo_action.triggered.disconnect()
        self.redo_action.triggered.disconnect()
        self.undo_action.triggered.connect(lambda: self._undo_inline_or_graph(False))
        self.redo_action.triggered.connect(lambda: self._undo_inline_or_graph(True))
        QApplication.instance().focusChanged.connect(self._inline_focus_changed)

    def open_project(self, project, *, confirm=True):
        if not super().open_project(project, confirm=confirm):
            return False
        self.tabs.setCurrentWidget(self.nodes_tab)
        self._show_frame(self.slider.value())
        return True

    def _reset_project(self, *, save_inline_workspace=True):
        self._close_inline(save_workspace=save_inline_workspace)
        super()._reset_project()
        self.tabs.setCurrentWidget(self.nodes_tab)

    def _refresh(self):
        super()._refresh()
        if hasattr(self, "playback_range_button"):
            self._refresh_playback_range()

    def _refresh_playback_range(self):
        has_frames = bool(self.project and self.project.frames)
        restricted = self._playback_range is not None
        self.playback_range_button.setEnabled(has_frames and self._live_previous_view is None)
        self.playback_range_button.setChecked(restricted)
        label = tr("Диапазон воспроизведения")
        if has_frames:
            first, last = self._playback_bounds()
            label = tr("Диапазон воспроизведения · {0}–{1}", first + 1, last + 1)
        self.playback_range_button.setToolTip(label)
        self.playback_range_button.setAccessibleName(label)
        self.reset_playback_range.setEnabled(restricted)
        self.node_editor.error_timeline.set_playback_range(self._playback_range)

    def _set_playback_range(self, bounds):
        if bounds != self._playback_range:
            self._playback_range = bounds
            self._pause_play()
            self._refresh_playback_range()

    def _set_playback_start(self):
        start = self.slider.value()
        self._set_playback_range((start, max(start, self._playback_bounds()[1])))

    def _set_playback_end(self):
        end = self.slider.value()
        self._set_playback_range((min(end, self._playback_bounds()[0]), end))

    def _edit_playback_range(self):
        self._pause_play()
        first, last = self._playback_bounds()
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("Диапазон воспроизведения"))
        form = QFormLayout(dialog)
        start = QSpinBox(dialog, objectName="playbackStart")
        end = QSpinBox(dialog, objectName="playbackEnd")
        for control, index, label in ((start, first, "Начальный кадр"), (end, last, "Конечный кадр")):
            control.setRange(1, self.slider.maximum() + 1)
            control.setValue(index + 1)
            control.setKeyboardTracking(False)
            control.setAccessibleName(tr(label))
            form.addRow(tr(label), control)
        start.valueChanged.connect(lambda value: end.setValue(max(value, end.value())))
        end.valueChanged.connect(lambda value: start.setValue(min(value, start.value())))
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        actions.accepted.connect(dialog.accept)
        actions.rejected.connect(dialog.reject)
        form.addRow(actions)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._set_playback_range((start.value() - 1, end.value() - 1))
        dialog.deleteLater()

    def _show_frame(self, index):
        if self.node_editor.active and self.project and 0 <= index < len(self.project.frames):
            self._frame_caption(index, self.node_editor.graph_frame if self._displayed_index == index else None)
        super()._show_frame(index)

    def _present_node_frame(self, index):
        if self.project and 0 <= index < len(self.project.frames):
            self._displayed_index = index
            if index == self.slider.value():
                self._frame_caption(index, self.node_editor.graph_frame)

    def _import_for_node(self):
        ident = self.node_editor.canvas.selected_id
        if ident is not None:
            node = self.node_editor.graph.node(ident)
            fps = node.params.get("fps", "auto")
            index = self.import_rate.findData(None if fps == "auto" else fps)
            if index >= 0:
                self.import_rate.setCurrentIndex(index)
        self._import()

    def _import(self):
        if self.threads:
            return
        selected, _ = QFileDialog.getOpenFileName(
            self, tr("Открыть видео"), "", tr("Видео (*.mov *.mp4 *.mkv *.avi *.mxf *.webm *.m4v);;Все файлы (*.*)"),
        )
        if selected:
            self._import_dropped(Path(selected))

    def _import_dropped(self, source):
        if self.threads:
            return
        ffmpeg, ffprobe = find_ffmpeg(), find_ffprobe()
        if not (ffmpeg and ffprobe):
            self._problem(Message("FFmpeg и ffprobe не найдены. Запустите Setup.ps1 из папки приложения."))
            return
        self._pause_play()
        dialog = NewProjectDialog(self, self.projects, video=source, frame_rates=FPS_CHOICES,
                                  requested_fps=self.import_rate.currentData(),
                                  before_create=self._confirm_project_switch)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        rate, target = dialog.requested_fps, dialog.project

        def work(progress, cancel):
            project = import_video(source, self.projects, ffmpeg=ffmpeg, ffprobe=ffprobe, requested_fps=rate,
                                   progress=progress, cancel=cancel, into=target)
            graph = Graph((Node("footage", "footage", 0., 0., {"fps": rate or "auto"}),))
            save_graph(project, graph, workflow=True)
            return project

        def finish(project):
            self.open_project(project, confirm=False)
            self.node_editor.canvas.select_node("footage")
            self.node_editor.pin("footage", lock=False)

        self._start("Импорт видео", work, finish)

    def _open_ply(self):
        if self.threads:
            return
        selected, _ = QFileDialog.getOpenFileName(self, tr("Открыть сплат-сцену"), "", tr("Гауссовы сплаты (*.ply)"))
        if not selected:
            return
        if self.project is None:
            dialog = NewProjectDialog(self, self.projects)
            dialog.name.setText(Path(selected).stem[:96])
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            self.open_project(dialog.project)
        editor = self.node_editor
        editor.canvas.add_node("splat_source")
        ident = editor.canvas.selected_id
        if ident and editor.graph.node(ident).kind == "splat_source":
            path = Path(selected).resolve()
            if path.is_relative_to(self.project.directory):
                file_name = path.relative_to(self.project.directory).as_posix()
            else:
                file_name = str(path)
            if editor.commit_graph(editor.graph.edit(ident, file=file_name)):
                editor.pin(ident)

    def _run_workflow_node(self, ident, *, save_mesh=False):
        if not self.project or self.threads:
            return
        editor = self.node_editor
        project, graph = self.project, editor.graph
        node = graph.node(ident)
        destination = None
        if CATALOG[node.kind].output or save_mesh:
            preferred = project.subdir("exports")
            try:
                preferred.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                self._problem(error_text(exc))
                return
            parent = QFileDialog.getExistingDirectory(self, tr("Папка для экспорта"), str(preferred))
            if not parent:
                return
            name = node.kind.removeprefix("export_").replace("_", "-")
            destination = unique_folder(Path(parent), name)
        preview = editor.result_preview(ident)

        def work(progress, cancel):
            context = Context(project, graph, execute=True, progress=progress, cancel=cancel, destination=destination,
                              live=True, node_started=progress)
            runner = GraphRunner(replace(context, execute=False) if save_mesh else context)
            result = runner.evaluate(ident)
            if save_mesh:
                progress(JobNode(ident, node.kind))
                result = export_mesh(context, result)
            if preview is None:
                return result, None, None
            return result, runner.resolved_value(preview[0]), runner.resolved_value(*preview)

        def finish(outcome):
            result, resolved, value = outcome
            completed = (graph, preview[0], resolved) if preview is not None else None
            editor.invalidate_results(completed)
            if not save_mesh:
                bench = editor.inline_workbench
                if bench is not None:
                    bench.reload_matte(graph.node(bench.node_id))
                else:
                    self._inline_key = None
            if preview is not None and editor.graph.evaluation_token is graph.evaluation_token:
                editor.present_result(*preview, value)
            if destination is not None:
                self.recent_export = result
                editor.output_saved(ident, result)
                self._message(Message("Экспорт готов · {0} · {1}", Message(SPECS[node.kind].title), result))
            else:
                self._message(Message("Нода выполнена · {0}", Message(SPECS[node.kind].title)))

        self._start(SPECS[node.kind].title, work, finish, live=bool(project.frames), job_kind=node.kind)

    def _open_planar_picker(self, point):
        editor = self.node_editor
        project, graph, ident = self.project, editor.graph, editor.canvas.selected_id
        if self.threads or project is None or ident is None or graph.node(ident).kind != "planar_tracker":
            return
        corner = None if point < 0 else point
        if editor.planar_editing:
            editor.arm_planar_corner(corner)
            return

        node = graph.node(ident)
        self._pause_play()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            runner = GraphRunner(Context(project, graph, execute=False))
            clip = runner.input(ident, "image")
            first, last = clip.project.tracking_range
            requested = node.params["reference"] - 1 if node.params["reference"] else self.slider.value()
            index = min(last, max(first, requested))
            frame = _image(plate_stream(clip).sample(index, max_side=4096, readonly=True).pixels)
            if min(frame.width(), frame.height()) < 8:
                raise ValueError(Message("Для планарного трекинга нужны кадры не меньше 8 × 8 px."))
        except (OSError, ValueError, RuntimeError) as error:
            frame_error = error_text(error)
        else:
            frame_error = None
        finally:
            QApplication.restoreOverrideCursor()
        if frame_error is not None:
            self._message(frame_error)
            editor._set_preview_note(frame_error)
            return

        if self.slider.minimum() <= index <= self.slider.maximum():
            self._seek(index)
        editor.begin_planar_edit(node, index, frame, clip.project.image_size, corner)

    def _schedule_inline(self):
        self._inline_timer.start(0)

    def _sync_inline(self):
        if self.threads or self._pending_close or self._close_dialog_open:
            return
        editor = self.node_editor
        ident = editor.inline_candidate if self.project else None
        if ident is None:
            self._release_inline()
            self._inline_key = None
            return
        graph, project = editor.graph, self.project
        node = graph.node(ident)
        kind = CATALOG[node.kind].inline_tool
        key = id(project), inline_key(graph, node)
        if key == self._inline_key:
            if editor.inline_workbench is not None:
                editor.inline_workbench.sync_parameters(node)
            return
        self._release_inline()
        self._inline_key = key
        editor.inline_note(None)
        index = self.slider.value()
        size = editor._preview_size()
        plates = editor._renderer.plates if editor._renderer is not None else None

        def work(_progress, cancel):
            try:
                return resolve_inline(Context(project, graph, cancel=cancel), node, kind, index, size, plates)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                return error_text(exc)

        def finish(result):
            if self.project is not project or editor.inline_candidate != ident:
                return
            if isinstance(result, str):
                editor.inline_note(result)
                return
            try:
                bench = InlineWorkbench(self, Context(project, graph), node, kind, *result)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                editor.inline_note(error_text(exc))
                return
            bench.frame_presented.connect(self._present_inline_frame)
            editor.attach_inline(bench)
            self._inline_has_focus = bool(bench._undo or bench._redo)
            self._refresh_history_actions()
            self._present_inline_frame(bench._displayed_index)
            self._message(Message("Правки ноды · {0}", Message(SPECS[node.kind].title)))

        self._start("Подготовка правки ноды", work, finish)

    def _release_inline(self, *, save_workspace=True):
        editor = self.node_editor
        bench = editor.inline_workbench
        if bench is not None:
            if save_workspace:
                bench.save_workspace()
            editor.detach_inline()
            self._inline_has_focus = False
            bench.dispose()
            self._refresh_history_actions()

    def _history_for_node(self, ident, key):
        previous = self._inline_histories.get(ident)
        if previous is None or previous[0] != key:
            previous = self._inline_histories[ident] = (key, ([], []))
        return previous[1]

    def _close_inline(self, *, save_workspace=False):
        self._release_inline(save_workspace=save_workspace)
        self._inline_histories.clear()
        self._inline_key = None
        if self._inline_preview is not None:
            self._inline_preview.shutdown()
            self._inline_preview = None

    def _record_graph_edit(self, before, after):
        self._inline_has_focus = False
        super()._record_graph_edit(before, after)

    def _sync_inline_frame(self, index, playing):
        bench = self.node_editor.inline_workbench
        if bench is not None:
            bench.sync_frame(index, playing)
            if not bench.local_job:
                self._present_inline_frame(bench._displayed_index)

    def _save_project(self):
        if not self.threads and (bench := self.node_editor.inline_workbench) is not None:
            if not bench.save_workspace():
                return False
        return super()._save_project()

    def _present_inline_frame(self, index):
        if index is None or not self.node_editor.inline_visible or not self.project:
            return
        self._displayed_index = index
        bench = self.node_editor.inline_workbench
        if self.slider.value() == index:
            self._frame_caption(index, bench._solved_frame(index))

    def _inline_changed(self, bench):
        editor = self.node_editor
        if editor.inline_workbench is bench:
            editor.invalidate_results()
            self._refresh_nodes(editor._depth_runtime)

    def _inline_parameters(self, bench, parameters, *, record=False):
        editor = self.node_editor
        if editor.inline_workbench is not bench:
            return False
        ident, graph = bench.node_id, editor.graph
        before = {name: graph.node(ident).params[name] for name in parameters}
        if parameters == before:
            return True
        if not editor.commit_graph(graph.edit(ident, **parameters), record=False):
            return False
        if record:
            bench._record_tool_edit(bench._restore_parameters, (before,), (parameters,))
        bench.sync_parameters(editor.graph.node(ident))
        return True

    def _inline_focus_changed(self, _old, focus):
        if focus is None or isinstance(focus, QMenu) or not self.isAncestorOf(focus):
            return
        bench = self.node_editor.inline_workbench
        self._inline_has_focus = bench is not None and (
            focus is bench.tool_panel or bench.tool_panel.isAncestorOf(focus)
            or focus is bench.preview or bench.preview.isAncestorOf(focus))
        self._refresh_history_actions()

    def _history_target(self):
        bench = self.node_editor.inline_workbench
        return bench if bench is not None and self._inline_has_focus else self

    def _refresh_history_actions(self):
        target = self._history_target()
        enabled = self.project is not None and self.threads is None
        self.undo_action.setEnabled(enabled and bool(target._undo))
        self.redo_action.setEnabled(enabled and bool(target._redo))

    def _undo_inline_or_graph(self, redo):
        target = self._history_target()
        source, destination = (target._redo, target._undo) if redo else (target._undo, target._redo)
        target._replay_edit(source, destination, int(redo))
        if target is not self:
            self._inline_changed(target)

    def _apply_language(self):
        super()._apply_language()
        if (bench := self.node_editor.inline_workbench) is not None:
            bench.refresh_appearance()
        elif self._inline_preview is not None:
            self._inline_preview.refresh_language()

    def _change_theme(self, theme):
        super()._change_theme(theme)
        if (bench := self.node_editor.inline_workbench) is not None:
            bench.refresh_appearance()

    def _idle(self):
        self._active_job_node(None)
        bench = self.node_editor.inline_workbench
        if bench is not None and bench.local_job:
            bench.end_job()
        super()._idle()
        self._schedule_inline()

    def _active_job_node(self, ident):
        self.node_editor.canvas.set_active_job_node(ident)

    def _resume_after_close_attempt(self):
        super()._resume_after_close_attempt()
        self._schedule_inline()

    def _shutdown_window(self):
        self._inline_timer.stop()
        self._close_inline()
        super()._shutdown_window()

    def _open_workflow_output(self, ident):
        path = self.node_editor.output_path(ident)
        if path is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _apply_live_frame(self, image, packet):
        editor = self.node_editor
        bench = editor.inline_workbench
        if bench is not None and bench.local_job:
            bench._apply_live_frame(image, packet)
        else:
            editor.show_live_plate()
            editor.plate.live_frame = image, packet
            editor.plate._layout_chrome()
            editor.plate.update()
        self.transport.setEnabled(False)
        self._transport_live = True
        self._frame_caption(packet.index, None)

    def _clear_live(self):
        super()._clear_live()
        if self._transport_live:
            self.transport.setEnabled(True)
            self._transport_live = False
        editor = self.node_editor
        bench = editor.inline_workbench
        if bench is not None and bench.local_job:
            bench._clear_live()
        if editor.plate.live_frame is not None:
            editor.plate.live_frame = None
            editor.plate._layout_chrome()
            editor.plate.update()
            editor.invalidate_results()
            self.transport.setEnabled(True)
            self._refresh()
