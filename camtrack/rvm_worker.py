"""Run the official RVM MobileNetV3 ONNX model on CPU or CUDA."""

from hashlib import file_digest
import json
from math import isfinite
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camtrack.i18n import Message
from camtrack.worker_messages import run_worker


MODEL_SIZE = 14_975_696
MODEL_SHA256 = "88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828"
_RECURRENT_INPUTS = ("r1i", "r2i", "r3i", "r4i")
_OUTPUTS = ("pha", "r1o", "r2o", "r3o", "r4o")
_CPU = "CPUExecutionProvider"
_CUDA = "CUDAExecutionProvider"


class _CudaError(RuntimeError):
    pass


def _read_frame(path, size):
    try:
        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error) as error:
        raise RuntimeError(Message("Не удалось прочитать кадр «{0}».", path.name)) from error
    if frame is None:
        raise RuntimeError(Message("Не удалось прочитать кадр «{0}».", path.name))
    if frame.shape[1::-1] != size:
        raise ValueError(Message("Размер изображения «{0}» отличается от размера шота.", path.name))
    rgb = np.ascontiguousarray(frame[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    rgb *= np.float32(1 / 255)
    return rgb


def _check_model(path):
    try:
        with path.open("rb") as model:
            valid = path.stat().st_size == MODEL_SIZE and file_digest(model, "sha256").hexdigest() == MODEL_SHA256
    except OSError:
        valid = False
    if not valid:
        raise ValueError(Message("Нужен официальный файл модели RVM MobileNetV3. Запустите Setup-RVM.ps1."))


def _preload_cuda():
    if os.name == "nt":
        # Other optional app runtimes already ship compatible CUDA 12 and cuDNN 9 DLLs.
        runtime = Path(__file__).resolve().parents[1] / ".runtime"
        vendored = Path(ort.__file__).resolve().parent.parent / "nvidia"
        if not (vendored / "cudnn" / "bin" / "cudnn64_9.dll").is_file():
            for role in ("passes", "sam31-venv", "gsplat-venv", "depth-venv", "passes-venv"):
                directory = runtime / role / "Lib" / "site-packages" / "torch" / "lib"
                if all((directory / name).is_file() for name in ("cublas64_12.dll", "cudnn64_9.dll", "cudart64_12.dll")):
                    ort.preload_dlls(directory=str(directory))
                    _preload_nvrtc(directory)
                    return
        _preload_nvrtc(vendored / "cuda_nvrtc" / "bin")
    ort.preload_dlls()


def _preload_nvrtc(directory):
    from ctypes import WinDLL

    # cuDNN resolves the CUDA compiler at its first kernel launch on Windows.
    for library in (*directory.glob("nvrtc-builtins64_*.dll"), directory / "nvrtc64_120_0.dll"):
        if library.is_file():
            WinDLL(str(library))


def _start_model(path, provider):
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    try:
        if provider == _CUDA:
            if _CUDA not in ort.get_available_providers():
                raise _CudaError("CUDAExecutionProvider is unavailable")
            _preload_cuda()
            providers = [(_CUDA, {"cudnn_conv_algo_search": "HEURISTIC", "use_tf32": "0"}), _CPU]
        else:
            providers = [_CPU]
        session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        session.disable_fallback()
        if session.get_providers()[0] != provider:
            raise _CudaError("ONNX Runtime did not initialize CUDAExecutionProvider")
        return session
    except Exception as error:
        if provider == _CUDA:
            raise _CudaError(str(error)) from error
        raise RuntimeError(Message("Не удалось загрузить модель RVM MobileNetV3 в ONNX Runtime.")) from error


class _Sequence:
    def __init__(self, checkpoint, ratio, provider):
        self.model = _start_model(checkpoint, provider)
        self.states = [np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in _RECURRENT_INPUTS]
        self.ratio = ratio
        self.binding = None
        if provider == _CUDA:
            try:
                self.binding = self.model.io_binding()
                self.states = [ort.OrtValue.ortvalue_from_numpy(state, "cuda") for state in self.states]
                self.binding.bind_cpu_input("downsample_ratio", ratio)
                self.binding.bind_output("pha", "cpu")
                for name in _OUTPUTS[1:]:
                    self.binding.bind_output(name, "cuda")
            except Exception as error:
                raise _CudaError(str(error)) from error

    def alpha(self, rgb, path):
        try:
            if self.binding is None:
                inputs = dict(zip(_RECURRENT_INPUTS, self.states), src=rgb, downsample_ratio=self.ratio)
                alpha, *self.states = self.model.run(_OUTPUTS, inputs)
                return alpha
            binding = self.binding
            binding.bind_cpu_input("src", rgb)
            for name, state in zip(_RECURRENT_INPUTS, self.states):
                binding.bind_ortvalue_input(name, state)
            self.model.run_with_iobinding(binding)
            binding.synchronize_outputs()
            alpha, *self.states = binding.get_outputs()
            return alpha.numpy()
        except Exception as error:
            if self.binding is not None:
                raise _CudaError(str(error)) from error
            raise RuntimeError(Message("RVM не смог обработать кадр «{0}».", path.name)) from error


def _write_alpha(path, alpha):
    scaled = np.clip(alpha, 0, 1)
    scaled *= 65535
    pixels = np.rint(scaled).astype(np.uint16)
    try:
        ok, buffer = cv2.imencode(".png", pixels, (cv2.IMWRITE_PNG_COMPRESSION, 3))
        if ok:
            buffer.tofile(path)
            return
    except (OSError, cv2.error) as error:
        raise RuntimeError(Message("Не удалось закодировать файл «{0}».", path.name)) from error
    raise RuntimeError(Message("Не удалось закодировать файл «{0}».", path.name))


def _read_manifest(path):
    try:
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        frames = manifest["frames"]
        width, height = manifest["size"]
        first = manifest["first"]
        start, end = manifest["output_range"]
        ratio = manifest["downsample_ratio"]
        checkpoint = Path(manifest["checkpoint"])
        device = manifest.get("device", "cpu")
        if (not isinstance(frames, list) or not all(isinstance(frame, str) for frame in frames)
                or not all(type(value) is int for value in (width, height, first, start, end))
                or min(width, height) < 1 or first < 0 or not 0 <= start <= end < len(frames)
                or type(ratio) not in (int, float) or not isfinite(ratio) or not 0 <= ratio <= 1
                or device not in ("auto", "gpu", "cpu")):
            raise ValueError
    except (OSError, TypeError, KeyError, ValueError, OverflowError) as error:
        raise ValueError(Message("Неверные параметры расчёта RVM.")) from error
    if not ratio:
        ratio = min(1., 512 / max(width, height))
    if min(width, height) * np.float32(ratio) < 1:
        raise ValueError(Message("Масштаб обработки RVM слишком мал для размера кадра."))
    return frames, (width, height), first, (start, end), np.asarray([ratio], np.float32), checkpoint, device


def _render_sequence(sequence, frames, size, first, start, end, output, backend):
    total = end - start + 1
    for index, filename in enumerate(frames[:end + 1]):
        path = Path(filename)
        alpha = sequence.alpha(_read_frame(path, size), path)
        if alpha.shape != (1, 1, size[1], size[0]) or not np.isfinite(alpha).all():
            raise ValueError(Message("RVM вернул некорректную альфу для кадра «{0}».", path.name))
        # Preserve recurrent warm-up through the requested subrange.
        if index >= start:
            _write_alpha(output / f"{first + index:06d}.png", alpha[0, 0])
            completed = index - start + 1
            if completed == 1 or completed == total or completed % 5 == 0:
                print(f"RVM · {backend} · {completed} / {total}", flush=True)


def render(manifest_path):
    frames, size, first, (start, end), ratio, checkpoint, device = _read_manifest(manifest_path)
    _check_model(checkpoint)
    output = manifest_path.parent / "alpha"
    output.mkdir()
    cv2.setNumThreads(1)
    if device == "gpu" or (device == "auto" and _CUDA in ort.get_available_providers()):
        try:
            _render_sequence(_Sequence(checkpoint, ratio, _CUDA), frames, size, first, start, end, output, "CUDA")
            return
        except _CudaError as error:
            if device == "gpu":
                raise RuntimeError(Message("Не удалось выполнить RVM на GPU. Запустите Setup-RVM.ps1 -Cuda и проверьте драйвер NVIDIA.")) from error
            print(f"RVM · CUDA → CPU ({error})", flush=True)
    # Restart at the first frame so that every alpha shares the same recurrent state history.
    _render_sequence(_Sequence(checkpoint, ratio, _CPU), frames, size, first, start, end, output, "CPU")


if __name__ == "__main__":
    run_worker(render, Path(sys.argv[1]))
