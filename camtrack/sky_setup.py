"""Acquire and convert the published PP-LiteSeg deployment model on demand."""

from argparse import ArgumentParser
from hashlib import file_digest
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.metadata import distribution
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from subprocess import CalledProcessError, run
import sys
import tarfile
from tempfile import TemporaryDirectory


_URL = "https://paddleseg.bj.bcebos.com/dygraph/demo/pp_liteseg_infer_model.tar.gz"
_ARCHIVE_SHA256 = "9f1fd8f447cb04a599f485adfa7053c3503532a7ecda11c8ba9cb3235c309585"
_PADDLE_DIR = "pp_liteseg_infer_model"
_EXPORTER = "paddle2onnx==1.3.1"


def _convert(source, destination, model_id, width, height, classes):
    import onnx

    # The wheel's static exporter works on a deployed model directly. Importing
    # its generic Python front end would also load the Paddle training framework.
    name = "paddle2onnx_cpp2py_export"
    package = distribution("paddle2onnx").locate_file("paddle2onnx")
    extension = next((package / (name + suffix) for suffix in EXTENSION_SUFFIXES
                      if (package / (name + suffix)).is_file()), None)
    if extension is None:
        raise RuntimeError("Static Paddle2ONNX exporter was not found.")
    spec = spec_from_file_location(name, extension)
    exporter = module_from_spec(spec)
    spec.loader.exec_module(exporter)
    exported = exporter.export(str(source / "model.pdmodel"), str(source / "model.pdiparams"),
                               11, True, False, True, True, True, {}, "onnxruntime", "",
                               str(destination.with_suffix(".data")), False)
    model = onnx.load_model_from_string(exported)

    # PP-LiteSeg's two spatial context pools use 2×2 and 4×4 bins. The exporter
    # leaves these dynamic pools unresolved. At our fixed size the stride-32
    # features divide evenly, so regular average pooling is equivalent.
    unresolved = [node for node in model.graph.node if node.op_type == "AveragePool"
                  and any(attr.name == "kernel_shape" and list(attr.ints) == [-1, -1]
                          for attr in node.attribute)]
    for node, bins in zip(unresolved, (2, 4), strict=True):
        for attr in node.attribute:
            if attr.name in ("kernel_shape", "strides"):
                attr.ints[:] = [height // 32 // bins, width // 32 // bins]
    for dimension, size in zip(model.graph.input[0].type.tensor_type.shape.dim, (1, 3, height, width), strict=True):
        dimension.dim_value = size

    # Expose the logits before the deployed argmax so the graph can distinguish
    # high confidence sky from uncertain pixels along the silhouette.
    argmax, cast = model.graph.node[-2:]
    if (argmax.op_type != "ArgMax" or cast.op_type != "Cast"
            or cast.input[0] != argmax.output[0] or cast.output[0] != model.graph.output[0].name):
        raise RuntimeError("Unexpected output of the official PP-LiteSeg deployment model.")
    output = onnx.helper.make_tensor_value_info(argmax.input[0], onnx.TensorProto.FLOAT, [1, classes, height, width])
    del model.graph.node[-2:]
    del model.graph.output[:]
    model.graph.output.append(output)
    onnx.helper.set_model_props(model, {"ars_sky_model": model_id, "paddle_deploy_sha256": _ARCHIVE_SHA256})
    onnx.checker.check_model(model, full_check=True)
    onnx.save_model(model, destination)


def _check_model(path):
    import numpy as np

    from .sky_segmentation import load_sky_segmenter

    pixels = load_sky_segmenter(path)(np.zeros((48, 64, 3), dtype=np.uint8))
    if pixels.shape != (48, 64) or not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
        raise RuntimeError("PP-LiteSeg CPU check produced an invalid probability map.")


def _install(uv, archive):
    from .sky_segmentation import SKY_MODEL_ID, SKY_MODEL_PATH, _CLASS_COUNT, _INPUT_HEIGHT, _INPUT_WIDTH

    if SKY_MODEL_PATH.is_file():
        try:
            _check_model(SKY_MODEL_PATH)
        except (RuntimeError, ValueError):
            print("Replacing an unreadable PP-LiteSeg model.", flush=True)
        else:
            return
    SKY_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sky-setup-", dir=SKY_MODEL_PATH.parent) as temporary:
        workspace = Path(temporary)
        if archive is None:
            archive = workspace / "paddle-deploy.tar.gz"
            print("Downloading the official PaddleSeg PP-LiteSeg deployment archive.", flush=True)
            run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
                 "--connect-timeout", "20", "--max-time", "90", "--output", archive, _URL], check=True)
        with archive.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != _ARCHIVE_SHA256:
                raise RuntimeError("SHA-256 mismatch for the official PaddleSeg PP-LiteSeg model.")
        with tarfile.open(archive, "r:gz") as package:
            for name in ("model.pdmodel", "model.pdiparams"):
                package.extract(f"{_PADDLE_DIR}/{name}", workspace, filter="data")
        environment = workspace / "converter"
        run([uv, "venv", "--python", sys.executable, environment], check=True)
        python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        run([uv, "pip", "install", "--link-mode", "copy", "--python", python, _EXPORTER, "onnx==1.17.0"], check=True)
        output = workspace / SKY_MODEL_PATH.name
        try:
            run([python, "-B", "-X", "utf8", "-m", "camtrack.sky_setup", "--convert", workspace / _PADDLE_DIR,
                 output, SKY_MODEL_ID, str(_INPUT_WIDTH), str(_INPUT_HEIGHT), str(_CLASS_COUNT)], check=True,
                capture_output=True, text=True, encoding="utf-8", errors="replace")
        except CalledProcessError as error:
            raise RuntimeError(f"PP-LiteSeg conversion failed.\n{error.stdout}{error.stderr}") from error
        _check_model(output)
        output.replace(SKY_MODEL_PATH)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--uv", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--convert", nargs=6, help="Internal converter environment entry point.")
    options = parser.parse_args()
    if options.convert:
        source, destination, model_id, width, height, classes = options.convert
        _convert(Path(source), Path(destination), model_id, int(width), int(height), int(classes))
        return
    if options.uv is None:
        parser.error("--uv is required")
    _install(options.uv, options.archive)
    print("PP-LiteSeg sky detector is ready (ONNX Runtime CPU).")


if __name__ == "__main__":
    main()
