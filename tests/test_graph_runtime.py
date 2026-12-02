"""Ensure modules cannot send streams with a mismatched port type to downstream nodes."""

from pathlib import Path
import unittest

from camtrack.graph_runtime import GraphRunner
from camtrack.graph_types import Clip, Context, FrameStream
from camtrack.node_api import ALPHA, NodeSpec, NodeType
from camtrack.node_catalog import CATALOG
from camtrack.node_graph import Graph
from camtrack.project import ShotProject


class GraphRuntimeTest(unittest.TestCase):
    def test_rejects_wrong_stream_type_before_evaluating_downstream(self):
        def bogus_alpha(context, _node, _inputs):
            return FrameStream("depth", Clip(context.project), lambda *_args, **_options: None)

        module = NodeType("fixture_wrong_stream", NodeSpec("Invalid alpha fixture", outputs=(ALPHA,)), bogus_alpha)
        CATALOG.register(module)
        self.addCleanup(CATALOG.unregister, module.kind)
        graph = Graph().add(module.kind, 0, 0).add("invert_matte", 200, 0)
        source, invert = graph.nodes
        graph = graph.connect(source.id, "alpha", invert.id, "alpha")
        project = ShotProject(Path.cwd(), {"frames": []})
        runner = GraphRunner(Context(project, graph))
        with self.assertRaisesRegex(ValueError, "Invalid alpha fixture"):
            runner.evaluate(invert.id)
