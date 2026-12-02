"""Run the RVM graph plumbing without installing the external ONNX runtime."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camtrack.graph_runtime import GraphRunner
from camtrack.graph_shot import edit_project
from camtrack.graph_types import Context
from camtrack.matte import load_mattes, matte_root, matte_take_recipe_path
from camtrack.node_graph import Graph, Link, Node
from camtrack.project import ShotProject


class RvmIntegrationTest(unittest.TestCase):
    def test_promptless_matte_reuses_only_same_range_and_settings(self):
        with TemporaryDirectory() as directory:
            project = ShotProject(Path(directory), {
                "version": 1, "title": "Portable matte", "fps": "24", "image_size": [30, 20],
                "frames": [dict(index=index, file_name=f"{index:06d}.png", time_seconds=index / 24)
                           for index in range(4)],
            })
            graph = Graph((Node("plate", "footage", 0, 0),
                           Node("range", "clip_range", 200, 0, {"first": 2, "last": 4}),
                           Node("human", "rvm_matte", 400, 0)),
                          (Link("plate", "image", "range", "image"), Link("range", "image", "human", "image")))
            context = Context(project, graph)
            reader = GraphRunner(context)
            scoped = edit_project(context, graph.node("human"), reader.input("human", "image"))
            with self.assertRaisesRegex(ValueError, "RVM"):
                reader.evaluate("human", "alpha")
            self.assertFalse(scoped.directory.exists())
            values = []

            def worker(command, work, *_args):
                self.assertEqual(Path(command[-2]).name, "rvm_worker.py")
                payload = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
                self.assertEqual(payload["regions"], [])
                self.assertNotIn("text_prompt", payload)
                first = payload["first"]
                start, end = payload["output_range"]
                values.append((first, start, end, payload["downsample_ratio"], payload["device"]))
                output = work / "alpha"
                output.mkdir()
                alpha = cv2.imencode(".png", np.full((20, 30), 32768, dtype=np.uint16))[1]
                for index in range(start, end + 1):
                    alpha.tofile(output / f"{first + index:06d}.png")

            with (patch("camtrack.matte.matte_runtime", return_value=("python", "checkpoint")) as runtime,
                  patch("camtrack.matte._run_process", side_effect=worker)):
                alpha = GraphRunner(Context(project, graph, execute=True)).evaluate("human", "alpha")
                self.assertAlmostEqual(float(alpha.sample(2).pixels[0, 0]), 32768 / 65535)
                GraphRunner(Context(project, graph, execute=True)).evaluate("human", "alpha")
                runtime.assert_called_once_with("rvm", device="auto")

                recipe_path = matte_take_recipe_path(matte_root(scoped), load_mattes(scoped)[0])
                legacy_recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
                del legacy_recipe["device"]
                recipe_path.write_text(json.dumps(legacy_recipe), encoding="utf-8")
                GraphRunner(Context(project, graph.edit("human", device="cpu"), execute=True)).evaluate("human", "alpha")
                runtime.assert_called_once_with("rvm", device="auto")

                gpu = graph.edit("human", device="gpu")
                with self.assertRaisesRegex(ValueError, "RVM"):
                    GraphRunner(Context(project, gpu)).evaluate("human", "alpha")
                GraphRunner(Context(project, gpu, execute=True)).evaluate("human", "alpha")
                runtime.assert_called_with("rvm", device="gpu")

                changed = graph.edit("human", downsample_ratio=.5)
                narrower = changed.edit("range", first=3)
                with self.assertRaisesRegex(ValueError, "RVM"):
                    GraphRunner(Context(project, changed)).evaluate("human", "alpha")
                GraphRunner(Context(project, changed, execute=True)).evaluate("human", "alpha")
                with self.assertRaisesRegex(ValueError, "RVM"):
                    GraphRunner(Context(project, narrower)).evaluate("human", "alpha")
                GraphRunner(Context(project, narrower, execute=True)).evaluate("human", "alpha")
            self.assertEqual(values, [(1, 0, 2, 0., "auto"), (1, 0, 2, 0., "gpu"),
                                      (1, 0, 2, .5, "auto"), (2, 0, 1, .5, "auto")])
            self.assertEqual(len(load_mattes(scoped)), 1)
