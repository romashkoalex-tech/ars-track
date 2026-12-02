"""Automatic soft human alpha from Robust Video Matting MobileNetV3."""

from ..node_api import ALPHA, IMAGE, NodeSpec, NodeType, choice
from .matte import evaluate


SPEC = NodeSpec("Матте RVM MobileNetV3", "matte", (IMAGE,), (ALPHA,), (
    choice("device", "auto", "Устройство расчёта", (("Авто", "auto"), ("GPU", "gpu"), ("CPU", "cpu"))),
    choice("downsample_ratio", 0., "Масштаб анализа", (
        ("Авто", 0.), ("0,125", .125), ("0,25", .25), ("0,5", .5), ("1", 1.),
    )),
))
NODE = NodeType("rvm_matte", SPEC, evaluate, order=157, auto_preview=True)
