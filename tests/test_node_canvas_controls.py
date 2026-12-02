"""Graph gestures produce one accepted snapshot and keep the toolbar in sync."""

import unittest

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QContextMenuEvent, QImage
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QLineEdit, QMenu, QVBoxLayout, QWidget
from shiboken6 import isValid

from camtrack.i18n import tr
from camtrack.node_api import ALPHA, IMAGE, NodeSpec, NodeType, Port
from camtrack.node_catalog import CATALOG
from camtrack.node_canvas import GraphNavigation, NodeCanvas
from camtrack.node_graph import Graph, Node, default_graph


class NodeCanvasControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = QWidget()
        self.window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.window.resize(1080, 360)
        self.addCleanup(self.window.close)
        self.canvas = NodeCanvas()
        self.navigation = GraphNavigation(self.canvas)
        self.text = QLineEdit()
        column = QVBoxLayout(self.window)
        column.addWidget(self.navigation)
        column.addWidget(self.canvas, 1)
        column.addWidget(self.text)
        self.before = default_graph()
        self.edits = []
        self.canvas.graph_edited.connect(self._commit)
        self.window.show()
        self.canvas.set_graph(self.before, fit=True)
        self.app.processEvents()

    def _commit(self, graph):
        self.edits.append(graph)
        self.canvas.set_graph(graph)

    def _wire(self, target, socket):
        link = self.canvas.graph.source(target, socket)
        return next(item for item in self.canvas._loaded_wires if item.link == link)

    def _wire_point(self, target, socket):
        return self.canvas.mapFromScene(self._wire(target, socket).path().pointAtPercent(.5))

    def _card_point(self, ident):
        return self.canvas.mapFromScene(self.canvas._cards[ident].sceneBoundingRect().center())

    def _compact_point(self, ident):
        button = self.canvas._cards[ident].compact_button
        return self.canvas.mapFromScene(button.sceneBoundingRect().center())

    def _drag(self, start, end, button):
        view = self.canvas.viewport()
        QTest.mousePress(view, button, pos=start)
        QTest.mouseMove(view, end)
        QTest.mouseRelease(view, button, pos=end)

    def test_thumbnail_paints_inside_visible_expanded_card_without_moving_its_ports(self):
        canvas = self.canvas
        card = canvas._cards["matte"]
        bounds, anchor = card.sceneBoundingRect(), card.outputs["alpha"].scenePos()
        targets = canvas.thumbnail_targets()
        self.assertIn(("footage", "image", "image"), targets)
        self.assertIn(("matte", "alpha", "matte"), targets)
        self.assertIn(("depth", "z", "depth"), targets)
        self.assertFalse(any(ident == "png" for ident, _key, _type in targets))

        color = QColor("#df612e")
        image = QImage(112, 48, QImage.Format.Format_RGB32)
        image.fill(color)
        canvas.set_thumbnails({"matte": image})
        center = canvas.mapFromScene(card.mapToScene(card.thumbnail_rect().center()))
        snapshot = canvas.viewport().grab()
        self.assertEqual(snapshot.toImage().pixelColor(center * snapshot.devicePixelRatio()), color)
        self.assertEqual(card.sceneBoundingRect(), bounds)
        self.assertEqual(card.outputs["alpha"].scenePos(), anchor)
        self.assertIs(canvas.graph, self.before)
        self.assertEqual(self.edits, [])

        demand = QSignalSpy(canvas.thumbnail_targets_changed)
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=self._compact_point("matte"))
        self.assertTrue(canvas.graph.node("matte").compact)
        self.assertFalse(any(ident == "matte" for ident, _key, _type in canvas.thumbnail_targets()))
        canvas.set_thumbnails({"matte": image})
        self.assertEqual(canvas._thumbnails, {})
        canvas.centerOn(3100., 3100.)
        self.assertEqual(canvas.thumbnail_targets(), ())
        self.assertGreater(demand.count(), 0)

    def test_wire_hit_and_backspace_delete(self):
        self.canvas.zoom_by(-3)
        offset = QPoint(0, 4)
        QTest.mouseClick(self.canvas.viewport(), Qt.MouseButton.LeftButton, pos=self._wire_point("refine", "alpha") + offset)
        self.assertTrue(self._wire("refine", "alpha").isSelected())
        self.assertIsNone(self.canvas.selected_id)
        QTest.keyClick(self.canvas, Qt.Key.Key_Backspace)
        self.assertEqual(len(self.edits), 1)
        self.assertIsNone(self.canvas.graph.source("refine", "alpha"))
        self.assertEqual(self.canvas.graph.nodes, self.before.nodes)

    def test_vertical_graph_routes_top_to_bottom_and_keeps_an_independent_layout(self):
        canvas = self.canvas
        canvas.set_vertical(True)
        self.assertIs(canvas.graph, self.before)
        for wire in canvas._loaded_wires:
            self.assertGreater(wire.input.scenePos().y(), wire.output.scenePos().y())
            self.assertEqual(wire.input.y(), 0)
            self.assertEqual(wire.output.y(), wire.output.card.height)
        matte = canvas._cards["matte"]
        original_position = matte.x(), matte.y()
        canvas.select_node("matte")
        QTest.keyClick(canvas, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        moved = canvas.graph
        self.assertEqual(moved.node("matte").vertical_position, (original_position[0] + 12, original_position[1]))
        self.assertIs(moved.evaluation_token, self.before.evaluation_token)
        canvas.set_vertical(False)
        self.assertEqual((matte.x(), matte.y()), (self.before.node("matte").x, self.before.node("matte").y))
        canvas.set_vertical(True)
        self.assertEqual((matte.x(), matte.y()), moved.node("matte").vertical_position)
        canvas.set_graph(moved.reset_vertical_positions())
        self.assertEqual((matte.x(), matte.y()), original_position)

    def test_mixed_selection_deletes_as_one_snapshot(self):
        viewport = self.canvas.viewport()
        first = self._wire("refine", "alpha")
        second = self._wire("z_range", "z")
        QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=self._wire_point("refine", "alpha"))
        QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier, self._wire_point("z_range", "z"))
        QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier, self._card_point("png"))
        self.assertTrue(first.isSelected() and second.isSelected())
        self.assertEqual(self.canvas.selected_id, "png")
        QTest.keyClick(self.canvas, Qt.Key.Key_Delete)
        self.assertEqual(len(self.edits), 1)
        self.assertIsNone(self.canvas.graph.source("refine", "alpha"))
        self.assertIsNone(self.canvas.graph.source("z_range", "z"))
        self.assertNotIn("png", {node.id for node in self.canvas.graph.nodes})
        self.assertEqual(len(self.before.links) - len(self.canvas.graph.links), 3)
        self.canvas.set_graph(self.before)
        self.assertIsNotNone(self.canvas.graph.source("refine", "alpha"))

    def test_context_menu_disconnects_at_wire_and_input(self):
        for pos, target, socket in (
            (self._wire_point("refine", "alpha"), "refine", "alpha"),
            (self.canvas.mapFromScene(self.canvas._cards["png"].inputs["alpha"].scenePos()), "png", "alpha"),
        ):
            event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos, self.canvas.viewport().mapToGlobal(pos))
            self.canvas.contextMenuEvent(event)
            menu = next(menu for menu in self.canvas.findChildren(QMenu) if isValid(menu) and menu.isVisible())
            action = next(action for action in menu.actions() if action.text() == tr("Разорвать связь"))
            action.trigger()
            if isValid(menu) and menu.isVisible():
                menu.close()
            self.app.processEvents()
            self.assertIsNone(self.canvas.graph.source(target, socket))
        self.assertEqual(len(self.edits), 2)

    def test_add_connects_forward_and_selects_accepted_node(self):
        self.canvas.select_node("footage")
        self.canvas.add_node("depth")
        self.assertEqual(len(self.edits), 1)
        new = self.canvas.graph.nodes[-1]
        self.assertEqual(self.canvas.graph.source(new.id, "image").source, "footage")
        self.assertGreater(new.x, self.canvas._cards["footage"].sceneBoundingRect().right())
        self.assertIsNone(self.canvas.graph.source(new.id, "camera"))
        self.assertEqual(self.canvas.selected_id, new.id)
        self.assertEqual(self.canvas.graph.links[:-1], self.before.links)

    def test_vertical_add_uses_the_link_and_preserves_existing_layout(self):
        canvas = self.canvas
        canvas.set_vertical(True)
        before = {ident: card.pos() for ident, card in canvas._cards.items()}
        anchor = canvas._cards["footage"].sceneBoundingRect()
        canvas.select_node("footage")
        canvas.add_node("depth")
        added = canvas.graph.nodes[-1]
        card = canvas._cards[added.id].sceneBoundingRect()
        self.assertEqual(canvas.graph.source(added.id, "image").source, "footage")
        self.assertLess(card.top() - anchor.bottom(), 100)
        self.assertGreater(card.top(), anchor.bottom())
        self.assertTrue(all(canvas._cards[ident].pos() == pos for ident, pos in before.items()))
        self.assertFalse(any(card.intersects(canvas._cards[ident].sceneBoundingRect()) for ident in before))
        restored = Graph.from_dict(canvas.graph.as_dict())
        canvas.set_graph(restored, fit=True)
        self.assertTrue(all(canvas._cards[ident].pos() == pos for ident, pos in before.items()))
        self.assertEqual(canvas._cards[added.id].sceneBoundingRect(), card)

    def test_vertical_unconnected_add_respects_the_visible_area_and_avoids_collisions(self):
        canvas = self.canvas
        canvas.set_vertical(True)
        canvas.actual_size()
        canvas.centerOn(640., -640.)
        center = canvas.mapToScene(canvas.viewport().rect().center())
        canvas.add_node("clip_range", connect=False)
        first = canvas._cards[canvas.selected_id].sceneBoundingRect()
        self.assertLess((first.center() - center).manhattanLength(), 5)

        canvas.add_node("clip_range", position=first.topLeft(), connect=False)
        second = canvas._cards[canvas.selected_id].sceneBoundingRect()
        self.assertFalse(first.intersects(second))
        self.assertLess((second.center() - first.center()).manhattanLength(), 195)
        self.assertEqual(canvas.graph.links, self.before.links)

    def test_add_falls_back_only_to_free_compatible_input(self):
        partial = self.before.disconnect("intersect", "b")
        self.canvas.set_graph(partial)
        self.canvas.select_node("intersect")
        self.canvas.add_node("matte")
        connected = self.canvas.graph
        self.assertEqual(connected.source("intersect", "b").source, connected.nodes[-1].id)
        self.assertLess(self.canvas._cards[connected.nodes[-1].id].sceneBoundingRect().right(),
                        connected.node("intersect").x)
        self.assertEqual(connected.source("intersect", "a"), partial.source("intersect", "a"))
        self.assertEqual(len(self.edits), 1)

        self.canvas.select_node("intersect")
        self.canvas.add_node("matte")
        self.assertEqual(self.canvas.graph.links, connected.links)
        self.canvas.select_node("footage")
        self.canvas.add_node("depth", connect=False)
        self.assertEqual(self.canvas.graph.links, connected.links)

    def test_toolbar_and_canvas_shortcuts_pan_without_editing(self):
        nav, canvas = self.navigation, self.canvas
        nav.zoom_in.click()
        self.assertEqual(nav.zoom.text(), "116%")
        nav.zoom_out.click()
        self.assertEqual(nav.zoom.text(), "100%")
        QTest.keyClick(canvas, Qt.Key.Key_Plus, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(nav.zoom.text(), "116%")
        nav.actual.click()
        self.assertEqual(nav.zoom.text(), "100%")
        QTest.keyClick(canvas, Qt.Key.Key_Minus)
        self.assertEqual(nav.zoom.text(), "86%")
        QTest.keyClick(canvas, Qt.Key.Key_0)
        self.assertEqual(nav.zoom.text(), "100%")

        QTest.keyClick(canvas, Qt.Key.Key_H)
        self.assertTrue(nav.hand.isChecked())
        start = self._card_point("matte")
        before = canvas.mapToScene(start)
        self._drag(start, start + QPoint(39, 14), Qt.MouseButton.LeftButton)
        self.assertNotEqual(canvas.mapToScene(start), before)
        self.assertEqual(canvas.viewport().cursor().shape(), Qt.CursorShape.OpenHandCursor)
        self.assertEqual(self.edits, [])
        nav.hand.click()
        self.assertFalse(canvas.hand_enabled)
        before = canvas.mapToScene(start)
        self._drag(start, start + QPoint(28, 7), Qt.MouseButton.MiddleButton)
        self.assertNotEqual(canvas.mapToScene(start), before)

        self.text.setFocus()
        QTest.keyClicks(self.text, "h0+")
        self.assertEqual(self.text.text(), "h0+")
        self.assertFalse(nav.hand.isChecked())
        QTest.keyClick(canvas, Qt.Key.Key_Home)
        self.assertEqual(nav.zoom.text(), "100%")

    def test_move_rename_rewire_and_rejection_keep_unaffected_items(self):
        canvas = self.canvas
        cards = dict(canvas._cards)
        wires = dict(canvas._wire_by_link)
        selected = self.before.source("refine", "alpha")
        wires[selected].setSelected(True)
        canvas.select_node("footage")
        # Selecting a wire alongside a card must also survive property-only edits.
        wires[selected].setSelected(True)
        moved = self.before.move({"matte": (315., 60.)}).rename("matte", "Трамвай")
        canvas.set_graph(moved)
        self.assertTrue(all(canvas._cards[k] is card for k, card in cards.items()))
        self.assertTrue(all(canvas._wire_by_link[k] is wire for k, wire in wires.items()))
        self.assertTrue(wires[selected].isSelected())
        self.assertEqual(canvas.selected_id, "footage")
        self.assertEqual(cards["matte"].title, "Трамвай")
        self.assertIn(tr(CATALOG["matte"].spec.title), cards["matte"].toolTip())
        self.assertEqual(wires[selected].path().pointAtPercent(0), cards["matte"].outputs["alpha"].scenePos())
        changed = moved.disconnect("refine", "alpha")
        canvas.set_graph(changed)
        self.assertNotIn(selected, canvas._wire_by_link)
        self.assertIsNone(cards["matte"].outputs["alpha"].linked_type)
        self.assertIsNone(cards["refine"].inputs["alpha"].linked_type)
        canvas.set_graph(moved)
        self.assertEqual(cards["matte"].outputs["alpha"].linked_type, "matte")
        self.assertEqual(cards["refine"].inputs["alpha"].linked_type, "matte")
        self.assertTrue(all(canvas._wire_by_link[k] is wire for k, wire in wires.items() if k != selected))
        canvas.graph_edited.disconnect(self._commit)
        start = self._card_point("matte")
        self._drag(start, start + QPoint(-40, 20), Qt.MouseButton.LeftButton)
        self.assertEqual(canvas.graph, moved)
        self.assertEqual((cards["matte"].x(), cards["matte"].y()), (315., 60.))

    def test_compact_button_preserves_selection_and_wires_and_double_click_requests_preview(self):
        canvas = self.canvas
        canvas.select_node("matte")
        canvas.set_preview_node("matte")
        previews = QSignalSpy(canvas.node_preview_requested)
        card = canvas._cards["intersect"]
        input_socket, output_socket = card.inputs["b"], card.outputs["alpha"]
        incoming = self._wire("intersect", "b")
        outgoing = self._wire("png", "alpha")
        full_height, view_transform = card.height, canvas.transform()
        self.assertEqual(input_socket._visible_label, tr("Альфа B"))
        self._drag(self._compact_point("intersect"), self._card_point("intersect"), Qt.MouseButton.LeftButton)
        self.assertEqual(self.edits, [])
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=self._compact_point("intersect"))
        (compacted,) = self.edits
        self.assertTrue(compacted.node("intersect").compact)
        self.assertFalse(compacted.node("png").compact)
        self.assertIs(compacted.evaluation_token, self.before.evaluation_token)
        self.assertIs(compacted.links, self.before.links)
        self.assertEqual(canvas.transform(), view_transform)
        self.assertEqual(canvas.selected_id, "matte")
        self.assertEqual(canvas._preview_node, "matte")
        self.assertEqual(previews.count(), 0)
        self.assertIs(canvas._cards["intersect"], card)
        self.assertLess(card.height, full_height)
        self.assertFalse(input_socket._visible_label)
        self.assertEqual(incoming.path().pointAtPercent(1.), input_socket.scenePos())
        self.assertEqual(outgoing.path().pointAtPercent(0.), output_socket.scenePos())

        socket_point = canvas.mapFromScene(input_socket.scenePos())
        QTest.mouseDClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=socket_point)
        self.assertEqual(self.edits, [compacted])
        self.assertEqual(previews.count(), 0)
        QTest.mouseDClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=self._card_point("intersect"))
        self.assertEqual(self.edits, [compacted])
        self.assertEqual(previews.count(), 1)
        self.assertEqual(previews.at(0), ["intersect"])
        self.assertTrue(canvas.graph.node("intersect").compact)
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=self._compact_point("intersect"))
        self.assertEqual(len(self.edits), 2)
        self.assertEqual(canvas.graph, self.before)
        self.assertEqual(card.height, full_height)
        self.assertEqual(previews.count(), 1)

        canvas.set_vertical(True)
        canvas.centerOn(card)
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=self._compact_point("intersect"))
        self.assertTrue(canvas.graph.node("intersect").compact)
        self.assertEqual(input_socket.y(), 0)
        self.assertEqual(output_socket.y(), card.height)
        self.assertEqual(incoming.path().pointAtPercent(1.), input_socket.scenePos())
        self.assertEqual(outgoing.path().pointAtPercent(0.), output_socket.scenePos())
        self.assertEqual(previews.count(), 1)

    def _blank_point(self):
        view = self.canvas.viewport()
        return next(QPoint(x, y) for y in range(24, view.height() - 12, 24)
                    for x in range(40, view.width() - 12, 90) if not self.canvas.items(QPoint(x, y)))

    def test_context_and_focused_tab_open_the_searchable_add_menu(self):
        canvas, view = self.canvas, self.canvas.viewport()

        def context_add(point, other):
            event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, view.mapToGlobal(point))
            QApplication.sendEvent(view, event)
            menu = QApplication.activePopupWidget()
            self.assertIsInstance(menu, QMenu)
            self.assertIn(tr(other), [action.text() for action in menu.actions()])
            add = next(action for action in menu.actions() if action.text() == tr("Добавить ноду"))
            submenu = next(item for item in menu.findChildren(QMenu) if item.parentWidget() is menu)
            menu.setActiveAction(add)
            QTest.keyClick(menu, Qt.Key.Key_Right)
            self.assertTrue(submenu.isVisible())
            return submenu.findChild(QLineEdit, "nodeSearch")

        search = context_add(self._card_point("footage"), "Удалить выбранные ноды")
        QTest.keyClicks(search, "clip_range")
        QTest.keyClick(search, Qt.Key.Key_Return)
        linked = canvas.graph.nodes[-1]
        self.assertEqual((linked.kind, canvas.graph.source(linked.id, "image").source), ("clip_range", "footage"))
        self.app.processEvents()

        search = context_add(self._blank_point(), "Вписать граф")
        QTest.keyClick(search, Qt.Key.Key_Escape)
        if (popup := QApplication.activePopupWidget()) is not None:
            popup.close()
        self.app.processEvents()

        QApplication.setActiveWindow(self.window)
        self.text.setFocus()
        QTest.keyClick(self.text, Qt.Key.Key_Tab)
        self.assertIsNone(QApplication.activePopupWidget())
        canvas.setFocus()
        self.assertTrue(canvas.hasFocus())
        QTest.keyClick(canvas, Qt.Key.Key_Tab)
        menu = QApplication.activePopupWidget()
        self.assertIsInstance(menu, QMenu)
        search = menu.findChild(QLineEdit, "nodeSearch")
        search.setText("invert_matte")
        QTest.keyClick(search, Qt.Key.Key_Return)
        self.assertEqual(canvas.graph.nodes[-1].kind, "invert_matte")
        self.assertEqual(len(self.edits), 2)

    def _drop_socket(self, socket):
        point = self._blank_point()
        self._drag(self.canvas.mapFromScene(socket.scenePos()), point, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        return next(menu for menu in self.canvas.findChildren(QMenu) if isValid(menu) and menu.isVisible())

    def test_loose_output_picker_filters_by_type_and_binds_the_exact_socket(self):
        kind = "test_extra_image_picker"
        definition = NodeType(kind, NodeSpec("Multiple passes", outputs=(
            IMAGE, Port("second", "Second pass", "image"), ALPHA)), lambda *_: None)
        CATALOG.register(definition)
        self.addCleanup(CATALOG.unregister, kind)
        graph = Graph((Node("src", kind, 0., 0.), Node("other", "footage", 205., 0.)))
        self.canvas.set_graph(graph, fit=True)
        self.canvas.select_node("other")
        menu = self._drop_socket(self.canvas._cards["src"].outputs["second"])
        field = menu.findChild(QLineEdit, "nodeSearch")
        QTest.keyClicks(field, "invert_matte")
        self.assertFalse(any(a.isVisible() and a.data() for a in menu.actions()))
        field.selectAll()
        QTest.keyClicks(field, "Solve Camera")
        self.assertEqual([a.data() for a in menu.actions() if a.isVisible() and a.data()], ["solve_camera"])
        QTest.keyClick(field, Qt.Key.Key_Return)
        (edited,) = self.edits
        new = edited.nodes[-1]
        link = edited.source(new.id, "image")
        self.assertEqual((new.kind, link.source, link.output), ("solve_camera", "src", "second"))
        self.assertEqual(self.canvas.selected_id, new.id)
        self.canvas.set_graph(graph)
        self.assertEqual(self.canvas.graph.links, ())

    def test_loose_input_replaces_only_that_connection_after_a_choice(self):
        previous = self.before.source("intersect", "b")
        menu = self._drop_socket(self.canvas._cards["intersect"].inputs["b"])
        menu.close()
        self.app.processEvents()
        self.assertEqual(self.edits, [])
        self.assertEqual(self.canvas.graph.source("intersect", "b"), previous)
        menu = self._drop_socket(self.canvas._cards["intersect"].inputs["b"])
        search = menu.findChild(QLineEdit, "nodeSearch")
        search.setText("invert_matte")
        QTest.keyClick(search, Qt.Key.Key_Return)
        (edited,) = self.edits
        self.assertEqual(edited.source("intersect", "a"), self.before.source("intersect", "a"))
        self.assertEqual(edited.source("intersect", "b").source, edited.nodes[-1].id)
        self.assertIsNone(edited.source(edited.nodes[-1].id, "alpha"))
