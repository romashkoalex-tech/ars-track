"""Keep both displays of the node catalog in sync with its serialized schema."""

from collections import Counter
from pathlib import Path
import re
from string import Formatter
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QEvent, QLocale, QSettings, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QLineEdit

from qt_test_helpers import close_test_window

from camtrack.graph_types import Camera, Clip, Splats
from camtrack.i18n import tr
from camtrack.interface import apply_language
from camtrack.matte import ObjectMatte, save_mattes
from camtrack.node_api import PORT_TYPES
from camtrack.node_canvas import _PORT_LABELS
from camtrack.node_catalog import CATALOG, NodeCatalog
from camtrack.node_editor import DEPTH_UNITS
from camtrack.node_graph import Graph, Link, Node, save_graph
from camtrack.node_modules import NodeModules
from camtrack.node_render import DepthStatus
from camtrack.project import ShotProject
from camtrack.translations import ENGLISH
from camtrack.workflow_window import WorkflowWindow


def schema_captions(definition):
    spec = definition.spec
    yield from (spec.title, spec.group, definition.family, definition.preset)
    for port in (*spec.inputs, *spec.outputs):
        yield port.label
    for parameter in spec.parameters:
        yield from (parameter.label, parameter.suffix, parameter.file_filter, parameter.special_value_text)
        yield from (caption for caption, _ in parameter.choices)


def format_fields(template):
    return Counter((key, spec, conversion) for _, key, spec, conversion in Formatter().parse(template)
                   if key is not None)


def menu_paths(menu, ancestors=()):
    for action in menu.actions():
        path = (*ancestors, action.text())
        if action.menu() is not None:
            yield from menu_paths(action.menu(), path)
        elif action.data():
            yield action.data(), path


def tree_path(item):
    captions = []
    while item is not None:
        captions.append(item.text(0))
        item = item.parent()
    return tuple(reversed(captions))


class CatalogTranslationsTest(unittest.TestCase):
    def test_builtin_dictionary_and_depth_units(self):
        self.assertEqual(set(_PORT_LABELS), PORT_TYPES)
        captions = set(_PORT_LABELS.values()) | set(DEPTH_UNITS.values())
        for definition in NodeCatalog().values():
            captions.update(filter(None, schema_captions(definition)))
        for caption in sorted(captions):
            with self.subTest(caption=caption):
                if re.search("[А-Яа-яЁё]", caption):
                    self.assertIn(caption, ENGLISH)
                    self.assertTrue(ENGLISH[caption].strip())
                    self.assertNotRegex(ENGLISH[caption], "[А-Яа-яЁё]")
                else:
                    # Lens IDs, units, rates, named filters and product names can share the same label.
                    self.assertRegex(caption.strip(),
                                     r"^(?:[A-Z][A-Z_0-9]*|[0-9.,]+(?: px)?|px|%|Lanczos|gsplat \(CUDA\)|"
                                     r"Spirula \(Vulkan\)|Brush \(wgpu\))$")

    def test_translation_format_arguments(self):
        for source, translation in ENGLISH.items():
            with self.subTest(source=source):
                self.assertEqual(format_fields(source), format_fields(translation))


class CatalogLanguageSwitchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.addCleanup(apply_language, self.app, self.app.property("splatsLanguage") or "ru")
        # A module title, node name and project name can all coincide with captions.
        self.extension = "catalog_i18n_extension"
        modules = root / "modules"
        self.enterContext(patch("camtrack.node_modules._loaded", {}))
        installed = NodeModules(modules).create(self.extension, "Камера", "image")
        self.addCleanup(sys.modules.pop, installed.module.__name__, None)
        self.addCleanup(CATALOG.unregister, self.extension)
        self.definitions = NodeCatalog()
        self.object = ObjectMatte.new("Камера")
        frames = [dict(index=i, time_seconds=i / 24, file_name=f"{i:06d}.png") for i in range(3)]
        project = ShotProject(root / "shot", dict(version=1, title="Футаж", fps="24", frames=frames,
                                                  image_size=[48, 24]))
        project.frames_dir.mkdir(parents=True)
        image = QImage(48, 24, QImage.Format.Format_RGB32)
        image.fill(QColor("#485465"))
        for i in range(len(frames)):
            self.assertTrue(image.save(str(project.frame_path(i))))
        project.save()
        save_mattes(project, (self.object,))
        params = {"matte": {"source": "project", "object_id": self.object.id},
                  "splat_source": {"file": "Камера.ply"}}
        nodes = [Node(kind, kind, i * 180, 0, params.get(kind, {}), name="Футаж" if kind == "clip_range" else "")
                 for i, kind in enumerate((*self.definitions, self.extension))]
        nodes.append(Node("preview_solve", "solve_camera", 0, 100, {"advanced": True, "profile": "preview"}))
        nodes.append(Node("missing_matte", "matte", 180, 100, {"source": "project", "object_id": "0" * 32}))
        graph = Graph(tuple(nodes), (Link("depth", "z", "z_range", "z"),))
        save_graph(project, graph, workflow=True)
        settings = QSettings(str(root / "ui.ini"), QSettings.Format.IniFormat)
        settings.setValue("language", "en")
        apply_language(self.app, "en")
        with patch("camtrack.node_module_menu.modules_directory", return_value=modules):
            self.window = WorkflowWindow(settings=settings)
        self.addCleanup(self.close_window)
        self.window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.window.show()
        self.window.open_project(project)
        self.editor = self.window.node_editor
        self.app.processEvents()

    def close_window(self):
        close_test_window(self.window)
        self.window.deleteLater()
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def check_dictionary_controls(self, node, spec):
        panel = self.editor.properties
        expected = {parameter.key: parameter for parameter in spec.parameters if parameter.label}
        self.assertEqual(set(panel.controls), expected.keys())
        for key, parameter in expected.items():
            with self.subTest(parameter=key):
                _, label, control = panel.controls[key]
                self.assertEqual((label or control).text(), tr(parameter.label))
                if isinstance(control, QComboBox):
                    self.assertEqual([(control.itemText(i), control.itemData(i)) for i in range(control.count())],
                                     [(tr(caption), value) for caption, value in parameter.choices])
                    self.assertEqual(control.currentData(), node.params[key])
                elif isinstance(control, QLineEdit):
                    self.assertEqual(control.text(), node.params[key])
                elif isinstance(control, QCheckBox):
                    self.assertEqual(control.isChecked(), node.params[key])
                else:
                    self.assertEqual(control.value(), node.params[key])
                    self.assertEqual(control.suffix(), tr(parameter.suffix))
                    if parameter.special_value_text:
                        self.assertEqual(control.specialValueText(), tr(parameter.special_value_text))
                when = parameter.visible_when
                self.assertEqual(panel.form.isRowVisible(panel.rows[key]),
                                 when is None or node.params[when[0]] == when[1])

    def test_catalog_cards_inspector_and_authored_values_follow_language(self):
        for language in ("en", "ru", "en"):
            self.window._change_language(language)
            self.app.processEvents()
            paths = dict(menu_paths(self.editor.add.menu()))
            for node in self.editor.graph.nodes:
                with self.subTest(language=language, node=node.id):
                    definition = CATALOG[node.kind]
                    spec = definition.spec
                    self.editor.canvas.select_node(node.id)
                    title = "Камера" if node.kind == self.extension else tr(spec.title)
                    self.assertEqual(self.editor.node_name.placeholderText(), title)
                    self.assertEqual(self.editor.node_name.text(), node.name)
                    card = self.editor.canvas._cards[node.id]
                    self.assertEqual(card.title, node.name or title)
                    location = tuple(tr(group) for group in (spec.group, definition.family) if group)
                    location += (tr(definition.preset) if definition.preset else title,)
                    item, _ = self.editor.node_library._leaves[node.kind]
                    self.assertEqual(tree_path(item), location)
                    self.assertEqual(paths[node.kind], location)
                    for ports, sockets in ((spec.inputs, card.inputs), (spec.outputs, card.outputs)):
                        for port in ports:
                            tip = sockets[port.key].toolTip()
                            self.assertIn(tr(port.label), tip)
                            self.assertIn(tr(_PORT_LABELS[port.type]), tip)
                            if language == "en":
                                self.assertNotRegex(tip, "[А-Яа-яЁё]")
                    if node.kind == "refine":
                        self.assertEqual(self.editor.refine_edits.text(), tr("Применять правки матте"))
                    elif node.kind == "z_range":
                        self.assertEqual(self.editor.auto_z.text(), tr("Весь диапазон Z"))
                        self.assertEqual(self.editor.invert.text(), tr("Инверсия"))
                        for units, caption in DEPTH_UNITS.items():
                            self.editor._depth_status = DepthStatus(units, (1., 5.), 0, 2)
                            self.editor._update_z_controls(node)
                            self.assertEqual(self.editor.units.text(), tr(caption))
                    else:
                        self.check_dictionary_controls(node, spec)
                    if node.kind == "matte":
                        ident = node.params["object_id"]
                        caption = self.object.name if ident == self.object.id else tr("Объект отсутствует")
                        self.assertEqual(self.editor.project_objects.currentText(), caption)
                        self.assertEqual(self.editor.project_objects.currentData(), ident)
            self.assertEqual(self.editor.canvas._subtitles["footage"], "Футаж")
            self.assertEqual(self.editor.canvas._subtitles["matte"], self.object.name)
            locale = QLocale()
            camera = Camera(Clip(self.editor.project), {"frames": [], "summary": {"p95_error_px": 1.75}})
            self.assertIn(locale.toString(1.75, "f", 2), self.editor._inspector_diagnostics(camera))
            splats = Splats(Path("sample.ply"), info={"gaussians": 12000})
            self.assertIn(locale.toString(12000), self.editor._inspector_diagnostics(splats))
