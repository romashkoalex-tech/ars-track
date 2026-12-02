import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from camtrack.graph_shot import _path_fields
from camtrack.project import create_project
from camtrack.splats import _select_engine, find_gsplat_python


class SplatEngineTest(unittest.TestCase):
    def test_cuda_runtime_matches_the_installed_nvidia_architecture(self):
        legacy, blackwell = Path("python-cu124"), Path("python-sm120")
        runtimes = {"gsplat": legacy, "gsplat-blackwell": blackwell}
        with (
            patch.dict(os.environ, {"CAMTRACK_GSPLAT_PYTHON": ""}),
            patch("camtrack.splats.sys.platform", "win32"),
            patch("camtrack.splats.find_runtime_python", side_effect=lambda role, **_: runtimes[role]),
            patch("camtrack.splats._nvidia_compute_capabilities") as capabilities,
        ):
            capabilities.return_value = frozenset({"12.0"})
            self.assertEqual(find_gsplat_python(), blackwell)
            capabilities.return_value = frozenset({"8.9"})
            self.assertEqual(find_gsplat_python(), legacy)

    def test_auto_uses_cuda_only_after_a_successful_probe(self):
        python, brush = Path("python-cuda"), Path("brush")

        def gpu_probe(_command, _cwd, log, _cancel, *, timeout):
            log.write_text('{"backend":"gsplat","cuda_version":"12.4"}\n', encoding="utf-8")

        with (TemporaryDirectory() as directory,
              patch("camtrack.splats.find_gsplat_python", return_value=python),
              patch("camtrack.splats.find_spirula", return_value=None),
              patch("camtrack.splats.find_brush", return_value=brush) as find_brush):
            work = Path(directory)
            with patch("camtrack.splats._run_process", side_effect=gpu_probe):
                self.assertEqual(_select_engine("auto", work, None, None), ("gsplat", python))
                find_brush.assert_not_called()
            with patch("camtrack.splats._run_process", side_effect=RuntimeError("No CUDA")):
                self.assertEqual(_select_engine("auto", work, None, None), ("brush", brush))
                with self.assertRaisesRegex(RuntimeError, "No CUDA"):
                    _select_engine("gsplat", work, None, None)

    def test_manual_brush_skips_cuda_and_interrupted_auto_stays_canceled(self):
        brush = Path("brush")
        with TemporaryDirectory() as directory, patch("camtrack.splats.find_gsplat_python", return_value=Path("python")), patch(
                "camtrack.splats.find_brush", return_value=brush) as find_brush, patch(
                "camtrack.splats._run_process", side_effect=InterruptedError) as probe:
            work = Path(directory)
            self.assertEqual(_select_engine("brush", work, None, None), ("brush", brush))
            probe.assert_not_called()
            find_brush.reset_mock()
            with self.assertRaises(InterruptedError):
                _select_engine("auto", work, None, None)
            find_brush.assert_not_called()

    def test_scene_paths_round_trip_with_either_project_separator(self):
        with TemporaryDirectory() as directory:
            project = create_project(Path(directory), "Portable scene")
            path = project.directory / "work" / "scene" / "scene.ply"
            record = _path_fields(project, {"ply": str(path)}, relative=True)
            self.assertEqual(record["ply"], "work/scene/scene.ply")
            legacy = {"ply": r"work\scene\scene.ply"}
            for value in (legacy, record):
                self.assertEqual(Path(_path_fields(project, value, relative=False)["ply"]), path)

    def test_mac_auto_can_use_brush_without_a_cuda_probe(self):
        brush = Path("brush_app")
        with (TemporaryDirectory() as directory, patch.dict(os.environ, {"CAMTRACK_GSPLAT_PYTHON": ""}),
              patch("camtrack.splats.sys.platform", "darwin"),
              patch("camtrack.splats.find_spirula", return_value=None),
              patch("camtrack.splats.find_brush", return_value=brush),
              patch("camtrack.splats._run_process") as probe):
            self.assertEqual(_select_engine("auto", Path(directory), None, None), ("brush", brush))
            probe.assert_not_called()

    def test_auto_checks_vulkan_for_both_representations_and_brush_only_for_volume(self):
        spirula, brush = Path("spirula"), Path("brush")

        def vulkan_probe(_command, _cwd, log, _cancel, *, timeout):
            log.write_text("Devices:\n  * [0] Intel(R) Graphics (integrated, 8192 MB)\n"
                           "error: probe does not look like a supported dataset.\n", encoding="utf-8")
            raise RuntimeError("The device probe has no dataset")

        def unavailable(_command, _cwd, log, _cancel, *, timeout):
            log.write_text("No Vulkan device\n", encoding="utf-8")
            raise RuntimeError("No Vulkan device")

        with (TemporaryDirectory() as directory,
              patch("camtrack.splats.find_gsplat_python", return_value=None),
              patch("camtrack.splats.find_spirula", return_value=spirula),
              patch("camtrack.splats.find_brush", return_value=brush) as find_brush,
              patch("camtrack.splats._run_process", side_effect=vulkan_probe) as run):
            work = Path(directory)
            for representation in ("3dgs", "2dgs"):
                self.assertEqual(_select_engine("auto", work, None, None, representation=representation),
                                 ("spirula", spirula))
                command = run.call_args.args[0]
                self.assertEqual(command[command.index("--primitive") + 1], representation)
            find_brush.assert_not_called()
            run.side_effect = unavailable
            self.assertEqual(_select_engine("auto", work, None, None), ("brush", brush))
            with self.assertRaisesRegex(RuntimeError, "No Vulkan device"):
                _select_engine("auto", work, None, None, representation="2dgs")
            with self.assertRaisesRegex(RuntimeError, "No Vulkan device"):
                _select_engine("spirula", work, None, None)
