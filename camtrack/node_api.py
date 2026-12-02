"""Stable declarations for a built-in or locally installed AR:S_Track node."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace


API_VERSION = 1
REFINE_LIMIT = 64.
Z_LIMIT = 1_000_000_000.
Scalar = str | bool | int | float
PORT_TYPES = frozenset(("image", "matte", "depth", "camera", "tracks", "tracking_mask", "splats", "mesh", "any"))


@dataclass(frozen=True)
class Port:
    key: str
    label: str
    type: str
    optional: bool = False
    explicit_preview: bool = False  # Exclude from automatic viewport and thumbnail selection.


@dataclass(frozen=True)
class Parameter:
    key: str
    default: Scalar
    accepts: Callable[[object], bool]
    label: str = ""
    minimum: int | float = 0
    maximum: int | float = 0
    choices: tuple[tuple[str, Scalar], ...] = ()
    suffix: str = ""
    visible_when: tuple[str, Scalar] | None = None
    file_filter: str | None = None
    decimals: int = 2
    step: int | float | None = None
    special_value_text: str | None = None


@dataclass(frozen=True)
class NodeSpec:
    title: str
    icon: str = "nodes"
    inputs: tuple[Port, ...] = ()
    outputs: tuple[Port, ...] = ()
    parameters: tuple[Parameter, ...] = ()
    group: str = "Матте и глубина"
    validate_params: Callable[[Mapping[str, Scalar]], None] | None = None


@dataclass(frozen=True)
class NodeType:
    """evaluate(context, node, inputs) returns a value, or a port-keyed dict for multiple outputs."""

    kind: str
    spec: NodeSpec
    evaluate: Callable
    output: bool = False
    runnable: bool = True
    inline_tool: str | None = None
    order: int = 0
    api_version: int = API_VERSION
    auto_preview: bool = False
    family: str = ""
    preset: str = ""


def number(key, default, low, high, label="", suffix="", *, visible_when=None, decimals=2, step=None,
           special_value_text=None):
    def accepts(value):
        return (type(value) in (int, float) and low <= value <= high
                and (type(default) is not int or type(value) is int))
    return Parameter(key, default, accepts, label, low, high, suffix=suffix, visible_when=visible_when,
                     decimals=decimals, step=step, special_value_text=special_value_text)


def boolean(key, default, label="", *, visible_when=None):
    return Parameter(key, default, lambda value: type(value) is bool, label, visible_when=visible_when)


def choice(key, default, label, options, *, visible_when=None):
    options = tuple(options)
    return Parameter(key, default, lambda value: any(type(value) is type(item) and value == item for _, item in options),
                     label, choices=options, visible_when=visible_when)


def string(key, default, label, *, max_length=32767, file_filter=None, visible_when=None):
    return Parameter(key, default, lambda value: isinstance(value, str) and len(value) <= max_length and "\x00" not in value,
                     label, file_filter=file_filter, visible_when=visible_when)


def optional(port):
    return replace(port, optional=True)


IMAGE = Port("image", "Изображение", "image")
ALPHA = Port("alpha", "Альфа", "matte")
DEPTH = Port("z", "Глубина Z", "depth")
CAMERA = Port("camera", "Камера", "camera")
TRACKS = Port("tracks", "2D-треки", "tracks")
MASK = Port("mask", "Маска трекинга", "tracking_mask")
SPLATS = Port("splats", "Сплаты", "splats")
MESH = Port("mesh", "Меш", "mesh")
A = Port("a", "Альфа A", "matte")
B = Port("b", "Альфа B", "matte")
