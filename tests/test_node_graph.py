from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from camtrack.node_catalog import CATALOG
from camtrack.node_graph import Graph, Link, Node, default_graph, graph_path, load_graph, save_graph
from camtrack.project import create_project, write_json


class NodeGraphTest(unittest.TestCase):
    def test_rewire_preserves_snapshot_and_only_replaces_one_input(self):
        initial = default_graph()
        self.assertEqual(initial.source("png", "alpha"), Link("intersect", "alpha", "png", "alpha"))
        edited = initial.connect("refine", "alpha", "png", "alpha")
        self.assertEqual(edited.source("png", "alpha"), Link("refine", "alpha", "png", "alpha"))
        self.assertEqual(initial.source("png", "alpha").source, "intersect")
        self.assertEqual(initial.source("intersect", "a"), edited.source("intersect", "a"))
        edited = edited.disconnect("png", "alpha").remove(("depth",))
        self.assertIsNone(edited.source("png", "alpha"))
        self.assertIsNone(edited.source("z_range", "z"))
        with self.assertRaises(KeyError):
            edited.node("depth")

    def test_invalid_replacement_keeps_existing_links(self):
        graph = default_graph()
        with self.assertRaises(ValueError):
            graph.connect("intersect", "alpha", "refine", "alpha")
        with self.assertRaises(ValueError):
            graph.connect("depth", "z", "refine", "alpha")
        with self.assertRaises(ValueError):
            graph.connect("matte", "missing", "refine", "alpha")
        self.assertEqual(graph.source("refine", "alpha").source, "matte")
        document = graph.as_dict()
        document["links"].append(Link("refine", "alpha", "png", "alpha").record())
        with self.assertRaises(ValueError):
            Graph.from_dict(document)

    def test_parameters_have_type_limits_and_are_immutable(self):
        graph = default_graph()
        self.assertTrue(graph.node("z_range").params["auto"])
        result = graph.edit("z_range", near=10, far=40, softness=1.5, auto=False)
        self.assertEqual(graph.node("z_range").params["near"], 0.)
        self.assertEqual(result.node("z_range").params["near"], 10)
        with self.assertRaises(TypeError):
            result.node("z_range").params["near"] = 12
        for changes in ({"near": 2.}, {"far": float("inf")}, {"softness": float("nan")}, {"invert": 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                graph.edit("z_range", **changes)
        with self.assertRaises(ValueError):
            graph.edit("matte", object_id="../other")

    def test_layout_and_names_share_only_the_original_evaluation(self):
        original = default_graph()
        moved = original.move({"matte": (12, -64)}).rename("matte", "  Пешеходы  ").set_compact("matte", True)
        self.assertEqual(moved.node("matte").name, "Пешеходы")
        self.assertEqual(original.node("matte").name, "")
        self.assertTrue(moved.node("matte").compact)
        self.assertFalse(original.node("matte").compact)
        self.assertIs(moved.evaluation_token, original.evaluation_token)
        self.assertIs(moved.source("refine", "alpha"), original.source("refine", "alpha"))
        self.assertEqual(Graph.from_dict(moved.as_dict()), moved)
        self.assertIsNot(moved.edit("refine", shift=3.).evaluation_token, original.evaluation_token)
        self.assertIsNot(moved.disconnect("png", "alpha").evaluation_token, original.evaluation_token)
        self.assertIsNot(replace(moved, nodes=moved.nodes).evaluation_token, moved.evaluation_token)
        self.assertNotIn("name", moved.rename("matte", "").node("matte").record())
        self.assertNotIn("compact", moved.set_compact("matte", False).node("matte").record())
        vertical = moved.move({"matte": (-20, 140)}, vertical=True)
        self.assertEqual(Graph.from_dict(vertical.as_dict()), vertical)
        self.assertEqual((vertical.node("matte").x, vertical.node("matte").y), (12, -64))
        self.assertIs(vertical.evaluation_token, original.evaluation_token)
        self.assertEqual(vertical.reset_vertical_positions(), moved)
        changed = vertical.edit("z_range", near=10, far=40, auto=False)
        reset = changed.reset_parameters("z_range")
        self.assertEqual(reset.node("z_range"), vertical.node("z_range"))
        self.assertEqual(reset.links, vertical.links)
        self.assertIs(reset.reset_parameters("z_range"), reset)
        for invalid in (None, "x" * 97, "один\nдва"):
            with self.assertRaises(ValueError):
                original.rename("matte", invalid)
        for invalid in (None, 0, "true"):
            with self.assertRaises(ValueError):
                original.set_compact("matte", invalid)

    def test_old_mask_operations_migrate_without_changing_ids_links_or_preview_sockets(self):
        modes = ("intersect", "union", "subtract")
        for version, filename in enumerate(("nodes.json", "nodes-v2.json", "nodes-v3.json", "nodes-v4.json"), 1):
            with self.subTest(version=version), TemporaryDirectory() as directory:
                project = create_project(Path(directory), "До объединения")
                path = project.subdir("work") / filename
                nodes = [dict(id=f"m{i}", kind=kind, x=i * 200, y=0, params={}) for i, kind in enumerate(modes)]
                links = [Link("m0", "alpha", "m1", "a").record(), Link("m1", "alpha", "m2", "b").record()]
                old = {"version": version, "nodes": nodes, "links": links.copy()}
                if version == 4:
                    nodes[-1]["name"] = "Итог"
                    old["legacy_previews"] = {"preview": ["m2", "alpha"]}
                else:
                    nodes.append(dict(id="preview", kind="viewer", x=700, y=0))
                    old["links"].append(Link("m2", "alpha", "preview", "input").record())
                write_json(path, old)
                before = path.read_bytes()
                graph = load_graph(project, workflow=True)
                self.assertEqual([(n.id, n.kind, n.params["operation"]) for n in graph.nodes],
                                 [(f"m{i}", "combine_mattes", mode) for i, mode in enumerate(modes)])
                self.assertEqual([edge.record() for edge in graph.links], links)
                self.assertEqual(graph.legacy_preview("preview"), ("m2", "alpha"))
                self.assertEqual(graph.node("m2").name, "Итог" if version == 4 else "")
                save_graph(project, graph, workflow=True)
                self.assertEqual(load_graph(project, workflow=True), graph)
                self.assertEqual(graph_path(project, workflow=True).name, "nodes-v12.json")
                self.assertEqual(path.read_bytes(), before)
        self.assertTrue(all(kind not in CATALOG for kind in modes))
        with self.assertRaises(ValueError):
            Graph.from_dict({"version": 4, "links": [], "nodes": [
                dict(id="u", kind="union", x=0, y=0, params={"unknown": True})]})

    def test_old_splat_parameters_survive_until_the_reconstruction_mode_is_changed(self):
        with TemporaryDirectory() as directory:
            project = create_project(Path(directory), "Saved reconstruction")
            old = project.subdir("work") / "nodes-v6.json"
            write_json(old, {"version": 6, "links": [], "nodes": [
                dict(id="scene", kind="build_splats", x=0, y=0, params={"steps": 900, "limit": 90000, "max_side": 1280}),
            ]})
            before = old.read_bytes()
            graph = load_graph(project, workflow=True)
            self.assertEqual(graph.node("scene").params["preset"], "custom")
            self.assertEqual(graph.node("scene").params["engine"], "auto")
            self.assertEqual(graph.node("scene").params["steps"], 900)
            self.assertEqual(graph.node("scene").params["max_side"], 1280)
            edited = graph.edit("scene", preset="detailed", engine="brush")
            save_graph(project, edited, workflow=True)
            self.assertEqual(load_graph(project, workflow=True), edited)
            self.assertEqual(old.read_bytes(), before)

    def test_round_trip_with_custom_work_folder_and_empty_graph(self):
        with TemporaryDirectory() as directory:
            project = create_project(Path(directory), "Нодовый тест", {"work": "Расчёты/Граф"})
            graph = load_graph(project).add("refine", -32, 64)
            ident = graph.nodes[-1].id
            graph = graph.move({ident: (-123.5, 200)}).edit(ident, feather=5.)
            graph = graph.connect("matte", "alpha", ident, "alpha").connect(ident, "alpha", "png", "alpha")
            save_graph(project, graph)
            self.assertEqual(load_graph(project), graph)
            self.assertTrue((project.directory / "Расчёты/Граф/nodes.json").is_file())
            save_graph(project, Graph())
            self.assertEqual(load_graph(project), Graph())

    @staticmethod
    def old_graph(version):
        graph = Graph((Node("viewer", "footage", 0, 0), Node("cam", "solve_camera", 200, 0),
                       Node("geometry", "export_geometry", 400, 0)), (
            Link("viewer", "image", "cam", "image"), Link("cam", "camera", "geometry", "camera"),
        ))
        document = graph.as_dict()
        document["version"] = version
        for ident in ("empty", "view-cam", "view-plate"):
            document["nodes"].append({"kind": "viewer", "id": ident, "x": 600, "y": 20})
        # Link order was independent of the order in which the Inspect nodes were created.
        document["links"].extend([Link("viewer", "image", "view-plate", "input").record(),
                                  Link("cam", "camera", "view-cam", "input").record()])
        return document

    def test_old_inspect_pins_follow_their_source_through_edit_and_reopen(self):
        self.assertNotIn("viewer", CATALOG)
        with self.assertRaises(ValueError):
            Graph().add("viewer", 0, 0)
        for version, name in ((1, "nodes.json"), (2, "nodes-v2.json"), (3, "nodes-v3.json")):
            with self.subTest(version=version), TemporaryDirectory() as directory:
                project = create_project(Path(directory), "Old graph")
                old_path = project.subdir("work") / name
                document = self.old_graph(version)
                write_json(old_path, document)
                original = old_path.read_bytes()
                graph = load_graph(project, starter=False, workflow=True)
                self.assertEqual([node.id for node in graph.nodes], ["viewer", "cam", "geometry"])
                self.assertEqual([link.record() for link in graph.links], document["links"][:2])
                self.assertEqual(graph.legacy_preview(None), ("cam", "camera"))
                self.assertEqual(graph.legacy_preview("view-plate"), ("viewer", "image"))
                self.assertIn("empty", graph.legacy_previews)
                self.assertIsNone(graph.legacy_preview("empty"))
                self.assertNotIn("viewer", graph.legacy_previews)
                self.assertEqual(graph.node("viewer").params["legacy_optics"], version == 1)
                changed = graph.move({"cam": (234, -10)}).edit("cam", focal=1400)
                save_graph(project, changed, workflow=True)
                self.assertEqual(load_graph(project, starter=False, workflow=True), changed)
                self.assertEqual(old_path.read_bytes(), original)
                saved = json.loads(graph_path(project, workflow=True).read_text(encoding="utf-8"))
                self.assertFalse(any(node["kind"] == "viewer" for node in saved["nodes"]))
                removed = Graph.from_dict(saved).remove(["cam"])
                self.assertIsNone(removed.legacy_preview("view-cam"))
                self.assertEqual(removed.legacy_preview(None), ("viewer", "image"))
                self.assertEqual(changed.legacy_preview("view-cam"), ("cam", "camera"))

    def test_malformed_connections_to_retired_inspect_are_reported(self):
        original = self.old_graph(3)
        for link in (Link("absent", "camera", "empty", "input"),
                     Link("cam", "absent", "empty", "input"),
                     Link("cam", "camera", "view-cam", "input"),
                     Link("cam", "camera", "empty", "absent"),
                     Link("empty", "camera", "geometry", "camera")):
            with self.subTest(link=link):
                document = deepcopy(original)
                document["links"].append(link.record())
                with self.assertRaises(ValueError):
                    Graph.from_dict(document)

    def test_bad_schema_is_reported_and_preserved_on_load(self):
        with TemporaryDirectory() as directory:
            project = create_project(Path(directory), "Нодовый тест")
            path = graph_path(project)
            payload = b'{"version":99,"nodes":[],"links":[]}\n'
            path.write_bytes(payload)
            with self.assertRaises(ValueError):
                load_graph(project)
            self.assertEqual(path.read_bytes(), payload)
