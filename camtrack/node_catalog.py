"""Discover node modules and expose their declarations to the graph and UI."""

from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from importlib import import_module
import logging
from pkgutil import iter_modules
import re

from .i18n import Message, UserText
from .node_api import API_VERSION, PORT_TYPES, NodeSpec, NodeType, Parameter, Port
from .ui_profile import _validate_node, current_profile


_KEY = re.compile(r"[a-z][a-z0-9_]{0,63}")
_GROUPS = ("Источники", "Трекинг", "Сцена и оптика", "Матте и глубина", "Вывод", "Пользовательские")
_configured_cache = (None, None)


def _token(value):
    return isinstance(value, str) and _KEY.fullmatch(value)


def _validate_ports(ports, *, inputs):
    if not isinstance(ports, tuple):
        return False
    keys = set()
    for port in ports:
        if (not isinstance(port, Port) or not _token(port.key) or port.key in keys
                or not isinstance(port.label, str) or not port.label.strip() or port.type not in PORT_TYPES
                or type(port.optional) is not bool or not inputs and (port.optional or port.type == "any")
                or type(port.explicit_preview) is not bool or inputs and port.explicit_preview):
            return False
        keys.add(port.key)
    return True


def _validate_parameters(parameters):
    if not isinstance(parameters, tuple):
        return False
    settings = {}
    for item in parameters:
        if (not isinstance(item, Parameter) or not _token(item.key) or item.key in settings
                or type(item.default) not in (str, bool, int, float) or not callable(item.accepts)
                or not item.accepts(item.default)):
            return False
        settings[item.key] = item
    for item in parameters:
        if item.visible_when is not None:
            key, value = item.visible_when
            if key not in settings or key == item.key or not settings[key].accepts(value):
                return False
    return True


def validate_definition(definition):
    if not isinstance(definition, NodeType) or definition.api_version != API_VERSION:
        raise ValueError(Message("Модуль должен предоставлять NODE для API нод версии {0}.", API_VERSION))
    if not _token(definition.kind):
        raise ValueError(Message("Идентификатор ноды должен начинаться с латинской буквы и содержать a–z, 0–9 или _."))
    spec = definition.spec
    if (not isinstance(spec, NodeSpec) or not all(isinstance(text, str) and text.strip() for text in (spec.title, spec.group, spec.icon))
            or not _validate_ports(spec.inputs, inputs=True) or not _validate_ports(spec.outputs, inputs=False)
            or not _validate_parameters(spec.parameters) or not callable(definition.evaluate)
            or spec.validate_params is not None and not callable(spec.validate_params)
            or type(definition.runnable) is not bool or type(definition.output) is not bool
            or type(definition.auto_preview) is not bool or definition.auto_preview and not spec.outputs
            or not all(isinstance(label, str) and (not label or label.strip()) for label in
                       (definition.family, definition.preset)) or bool(definition.family) != bool(definition.preset)
            or type(definition.order) is not int or definition.output and spec.outputs
            or not definition.output and not spec.outputs):
        raise ValueError(Message("У модуля «{0}» некорректное описание ноды.", definition.kind))
    return definition


def _insert(result, definition):
    validate_definition(definition)
    if definition.kind in result:
        raise ValueError(Message("Нода с идентификатором «{0}» уже существует.", definition.kind))
    result[definition.kind] = definition


@cache
def _builtins():
    package = import_module(".nodes", __package__)
    result = {}
    for module in sorted(iter_modules(package.__path__), key=lambda item: item.name):
        if not module.ispkg and not module.name.startswith("_"):
            _insert(result, import_module(f".{module.name}", package.__name__).NODE)
    return result


def _configured_builtins():
    global _configured_cache
    profile = current_profile()
    cached_profile, cached_definitions = _configured_cache
    if profile is cached_profile:
        return cached_definitions
    definitions = _builtins()
    custom = profile.get("nodes", {})
    result = definitions.copy() if custom else definitions
    for kind, override in custom.items():
        try:
            definition = definitions[kind]
            result[kind] = _validate_node(definition, override)
        except (KeyError, ValueError, TypeError) as error:
            logging.getLogger(__name__).warning("Could not configure node %s: %s", kind, error)
    _configured_cache = profile, result
    return result


def _sort_key(definition):
    group = definition.spec.group
    rank = _GROUPS.index(group) if group in _GROUPS else len(_GROUPS)
    return rank, group, definition.order, definition.kind


class NodeCatalog(Mapping):
    def __init__(self):
        self._extensions = {}

    def __getitem__(self, key):
        return self._extensions[key] if key in self._extensions else _configured_builtins()[key]

    def __iter__(self):
        return iter(definition.kind for definition in sorted((*_configured_builtins().values(), *self._extensions.values()),
                                                            key=_sort_key))

    def __len__(self):
        return len(_builtins()) + len(self._extensions)

    def check_extension(self, definition):
        validate_definition(definition)
        if definition.kind in self:
            raise ValueError(Message("Нода с идентификатором «{0}» уже существует.", definition.kind))
        if definition.inline_tool is not None:
            raise ValueError(Message("Модули пользователя задают настройки через общую панель параметров."))

    def register(self, definition):
        self.check_extension(definition)
        self._extensions[definition.kind] = replace(
            definition, spec=replace(definition.spec, title=UserText(definition.spec.title)),
            preset=UserText(definition.preset),
        )

    def unregister(self, kind):
        return self._extensions.pop(kind, None)


CATALOG = NodeCatalog()


class _Specifications(Mapping):
    def __getitem__(self, kind):
        return CATALOG[kind].spec

    def __iter__(self):
        return iter(CATALOG)

    def __len__(self):
        return len(CATALOG)


SPECS = _Specifications()
