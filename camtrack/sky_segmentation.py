"""Local PP-LiteSeg sky probabilities in the source plate's pixel space."""

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .i18n import Message
from .local_tools import RUNTIME


SKY_MODEL_ID = "pp-liteseg-cityscapes-9f1fd8f4-640x384-v1"
SKY_MODEL_PATH = RUNTIME / "models" / f"{SKY_MODEL_ID}.onnx"
_INPUT_WIDTH, _INPUT_HEIGHT = 640, 384
_CLASS_COUNT, _SKY_CLASS = 19, 10
_SETUP_REQUIRED = "Для автоматической маски неба запустите Setup-Sky.ps1."
_INVALID_MODEL = "Модель маски неба несовместима. Повторно запустите Setup-Sky.ps1."


def load_sky_segmenter(model_path: Path = SKY_MODEL_PATH) -> Callable[[np.ndarray], np.ndarray]:
    """Return a CPU classifier accepting a BGR uint8 image and returning H×W float32 probabilities."""
    if not model_path.is_file():
        raise RuntimeError(Message(_SETUP_REQUIRED))
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError(Message(_SETUP_REQUIRED)) from error

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    try:
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    except Exception as error:
        raise RuntimeError(Message(_INVALID_MODEL)) from error
    (input_info,), (output_info,) = session.get_inputs(), session.get_outputs()
    if (input_info.shape != [1, 3, _INPUT_HEIGHT, _INPUT_WIDTH]
            or output_info.shape != [1, _CLASS_COUNT, _INPUT_HEIGHT, _INPUT_WIDTH]
            or session.get_modelmeta().custom_metadata_map.get("ars_sky_model") != SKY_MODEL_ID):
        raise RuntimeError(Message(_INVALID_MODEL))

    def classify(image):
        height, width = image.shape[:2]
        scale = min(_INPUT_WIDTH / width, _INPUT_HEIGHT / height)
        resized_w = max(1, round(width * scale))
        resized_h = max(1, round(height * scale))
        left, top = (_INPUT_WIDTH - resized_w) // 2, (_INPUT_HEIGHT - resized_h) // 2
        interpolation = cv2.INTER_AREA if scale < 1. else cv2.INTER_LINEAR
        resized = cv2.resize(image, (resized_w, resized_h), interpolation=interpolation)
        padded = cv2.copyMakeBorder(resized, top, _INPUT_HEIGHT - top - resized_h,
                                    left, _INPUT_WIDTH - left - resized_w, cv2.BORDER_REPLICATE)
        # PaddleSeg deploy converts BGR to RGB and applies mean/std of 0.5 per channel.
        tensor = np.ascontiguousarray(padded[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        tensor *= np.float32(2. / 255.)
        tensor -= np.float32(1.)
        (logits,) = session.run([output_info.name], {input_info.name: tensor})
        values = logits[0, :, top:top + resized_h, left:left + resized_w]
        values -= values.max(axis=0)
        np.exp(values, out=values)
        sky = values[_SKY_CLASS] / values.sum(axis=0)
        return cv2.resize(sky, (width, height), interpolation=cv2.INTER_LINEAR)

    return classify
