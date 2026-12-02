"""Read the authored interface data used by AR:S_Track at startup."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from functools import cache
import json
import logging
from pathlib import Path
import re
from string import Formatter
from tempfile import NamedTemporaryFile

from .translations import ENGLISH


PROFILE_PATH = Path(__file__).with_name("assets") / "ui-profile.json"
_LANGUAGES = {"ru", "en"}
_MENU_ID = re.compile(r"[a-z][a-z0-9_.-]{0,79}")
_NODE_FIELDS = {"title", "group", "order", "family", "preset", "inputs", "outputs", "parameters", "parameter_order"}
_PARAMETER_FIELDS = {"label", "default", "suffix", "special", "choices"}
_live_profile = None


class ProfileText(str):
    """A caption with node- or menu-specific translations."""

    def __new__(cls, original, translations):
        text = super().__new__(cls, original or translations.get("ru") or translations.get("en", ""))
        text.original = original
        text.translations = translations
        return text

    def __getnewargs__(self):
        return self.original, self.translations


def profile_text(original, translations=None):
    return ProfileText(original, translations) if translations else original


def read_profile(path=None):
    try:
        data = json.loads(Path(PROFILE_PATH if path is None else path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"version": 1}
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Неподдерживаемая версия профиля интерфейса.")
    return data


@cache
def _bundled_profile():
    try:
        profile = read_profile()
        _validate_header(profile)
        return profile
    except (OSError, ValueError) as error:
        logging.getLogger(__name__).warning("Could not load the interface profile: %s", error)
        return {}


def current_profile():
    profile = _live_profile
    return _bundled_profile() if profile is None else profile


def set_live_profile(profile):
    global _live_profile
    if profile == _live_profile:
        return False
    if profile is None:
        _bundled_profile.cache_clear()
    _live_profile = profile
    return True


def _labels(source):
    return {"ru": source, "en": ENGLISH.get(source, source)}


def _command(ident, source):
    return {"id": ident, "type": "command", "command": ident, "label": _labels(source)}


def _menu(ident, source, children):
    return {"id": ident, "type": "menu", "label": _labels(source), "children": children}


@cache
def _base_menu():
    from .theme import THEME_CHOICES

    return [
        _menu("file", "Файл", [
            _command("file.new", "Новый проект…"),
            _command("file.import", "Импортировать видео…"),
            _command("file.open", "Открыть проект…"),
            _command("file.save", "Сохранить проект"),
            _command("file.close", "Закрыть проект"),
            _command("file.open_splats", "Открыть сплат-сцену PLY…"),
            _command("file.projects", "Папка для новых проектов…"),
            _command("file.reset_results", "Очистить кэш и результаты…"),
            {"id": "file.separator", "type": "separator"},
            _command("file.exit", "Выход"),
        ]),
        _menu("edit", "Правка", [
            _command("edit.undo", "Отменить действие"),
            _command("edit.redo", "Повторить действие"),
        ]),
        _menu("settings", "Настройки", [
            _menu("settings.theme", "Тема", [
                _command(f"settings.theme.{value}", title) for title, value in THEME_CHOICES
            ]),
            _menu("settings.language", "Язык", [
                _command("settings.language.ru", "Русский"),
                _command("settings.language.en", "English"),
            ]),
            _menu("settings.graph_layout", "Раскладка графа", [
                _command("settings.graph_layout.horizontal", "Снизу · слева направо"),
                _command("settings.graph_layout.vertical", "Сбоку · сверху вниз"),
            ]),
        ]),
        _menu("about", "О программе", [
            _command("about.guide", "Руководство пользователя"),
            _command("about.info", "Об AR:S_Track…"),
        ]),
        _menu("nodes", "Ноды", [
            _command("nodes.create", "Создать модуль ноды…"),
            _command("nodes.install", "Установить модуль ноды…"),
            _command("nodes.folder", "Открыть папку модулей"),
        ]),
    ]


def default_menu():
    return deepcopy(_base_menu())


def menu_rows(rows):
    for row in rows:
        yield row
        yield from menu_rows(row.get("children", ()))


def menu_commands():
    return {row["command"]: row["label"].copy()
            for row in menu_rows(_base_menu()) if row["type"] == "command"}


def _mapping(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"Поле «{field}» должно быть объектом.")
    return value


def _fields(value, allowed, field):
    if _mapping(value, field).keys() - allowed:
        raise ValueError(f"Неизвестное поле в «{field}».")


def _format_fields(text):
    return Counter((field, spec, conversion) for _, field, spec, conversion in Formatter().parse(text)
                   if field is not None)


def _validate_label(value, field, *, template=None, allow_empty=False):
    _fields(value, _LANGUAGES, field)
    for text in value.values():
        if not isinstance(text, str) or (not allow_empty and not text.strip()) or "\x00" in text:
            raise ValueError(f"Пустое или недопустимое название в «{field}».")
        if template is not None and _format_fields(text) != _format_fields(template):
            raise ValueError(f"В «{field}» должны сохраниться подстановки исходного текста.")


def _choice_identity(value):
    return type(value), value


def _validate_node(definition, custom):
    kind = definition.kind
    _fields(custom, _NODE_FIELDS, kind)
    for key in ("title", "family", "preset"):
        if key in custom:
            _validate_label(custom[key], f"{kind}.{key}")
    if "group" in custom and (not isinstance(custom["group"], str) or not custom["group"].strip()):
        raise ValueError(f"У ноды «{kind}» не указан раздел.")
    if "order" in custom and type(custom["order"]) is not int:
        raise ValueError(f"Порядок ноды «{kind}» должен быть целым числом.")

    for side in ("inputs", "outputs"):
        ports = _mapping(custom.get(side, {}), side)
        _fields(ports, {port.key for port in getattr(definition.spec, side)}, f"{kind}.{side}")
        for key, label in ports.items():
            _validate_label(label, f"{kind}.{side}.{key}")

    original = {parameter.key: parameter for parameter in definition.spec.parameters}
    params = _mapping(custom.get("parameters", {}), f"{kind}.parameters")
    _fields(params, original.keys(), f"{kind}.parameters")
    order = custom.get("parameter_order", [])
    if (not isinstance(order, list) or any(not isinstance(key, str) or key not in original for key in order)
            or len(set(order)) != len(order)):
        raise ValueError(f"Недопустимый порядок параметров ноды «{kind}».")
    for key, settings in params.items():
        field = f"{kind}.{key}"
        _fields(settings, _PARAMETER_FIELDS, field)
        parameter = original[key]
        for caption in ("label", "suffix", "special"):
            if caption in settings:
                _validate_label(settings[caption], f"{field}.{caption}", allow_empty=caption != "label")
        if "default" in settings and not parameter.accepts(settings["default"]):
            raise ValueError(f"Значение по умолчанию «{field}» не поддерживается.")
        if "choices" in settings:
            choices = settings["choices"]
            if not isinstance(choices, list):
                raise ValueError(f"Список значений «{field}» должен быть массивом.")
            values = []
            for row in choices:
                _fields(row, {"label", "value"}, field)
                value = row.get("value")
                if not parameter.accepts(value):
                    raise ValueError(f"Значение выбора «{field}» не поддерживается.")
                values.append(_choice_identity(value))
                _validate_label(row.get("label", {}), field)
            if Counter(values) != Counter(_choice_identity(value) for _, value in parameter.choices):
                raise ValueError(f"В «{field}» нужно сохранить исходные значения выбора.")
    configured = customize_node(definition, custom)
    if bool(configured.family) != bool(configured.preset):
        raise ValueError(f"Для ноды «{kind}» укажите и семейство, и название варианта.")
    if configured.spec.validate_params is not None:
        configured.spec.validate_params({p.key: p.default for p in configured.spec.parameters})
    return configured


def _validate_menu(rows, kinds):
    commands = menu_commands()
    used = set()
    schema = {
        "menu": {"label", "children"},
        "command": {"label", "command"},
        "node": {"label", "node"},
        "separator": set(),
    }

    def walk(items, *, root=False):
        if not isinstance(items, list):
            raise ValueError("Элементы меню должны быть списком.")
        for row in items:
            ident, kind = _mapping(row, "menu").get("id"), row.get("type")
            if not isinstance(ident, str) or not _MENU_ID.fullmatch(ident) or ident in used:
                raise ValueError(f"Недопустимый или повторный идентификатор меню «{ident}».")
            if not isinstance(kind, str) or kind not in schema or root and kind != "menu":
                raise ValueError(f"Неверный тип пункта меню «{ident}».")
            _fields(row, {"id", "type", *schema[kind]}, ident)
            used.add(ident)
            if "label" in row:
                _validate_label(row["label"], ident)
            if kind == "menu":
                if not row.get("label"):
                    raise ValueError(f"У меню «{ident}» нет названия.")
                walk(row.get("children", []))
            elif kind == "command":
                if not isinstance(row.get("command"), str) or row["command"] not in commands:
                    raise ValueError(f"У пункта меню «{ident}» неизвестная команда.")
            elif kind == "node":
                if not isinstance(row.get("node"), str) or row["node"] not in kinds:
                    raise ValueError(f"У пункта меню «{ident}» неизвестная нода.")

    walk(rows, root=True)


def _validate_header(profile):
    _fields(profile, {"version", "texts", "nodes", "menu"}, "profile")
    if type(profile.get("version")) is not int or profile["version"] != 1:
        raise ValueError("Неподдерживаемая версия профиля интерфейса.")
    texts = _mapping(profile.get("texts", {}), "texts")
    for source, translation in texts.items():
        if source not in ENGLISH:
            raise ValueError(f"Неизвестная строка интерфейса «{source}».")
        _validate_label(translation, source, template=source)
    _mapping(profile.get("nodes", {}), "nodes")


def validate_profile(profile):
    from .node_catalog import _builtins

    _validate_header(profile)
    nodes = _builtins()
    custom = profile.get("nodes", {})
    for kind, config in custom.items():
        if kind not in nodes:
            raise ValueError(f"Неизвестная нода «{kind}».")
        _validate_node(nodes[kind], config)
    if "menu" in profile:
        _validate_menu(profile["menu"], nodes)


def save_profile(path, profile):
    path = Path(path)
    validate_profile(profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".tmp", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(profile, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def customize_node(definition, custom):
    if not custom:
        return definition
    spec = definition.spec

    def relabel(ports, side):
        labels = custom.get(side, {})
        return tuple(replace(port, label=profile_text(port.label, labels.get(port.key))) for port in ports)

    def parameter(value):
        patch = custom.get("parameters", {}).get(value.key)
        if not patch:
            return value
        choices = value.choices
        default = patch.get("default", value.default)
        if not choices and type(value.default) is float:
            default = float(default)
        if "choices" in patch:
            captions = {_choice_identity(choice): caption for caption, choice in choices}
            choices = tuple((profile_text(captions[_choice_identity(row["value"])], row.get("label")), row["value"])
                            for row in patch["choices"])
        return replace(value, default=default, choices=choices,
                       label=profile_text(value.label, patch.get("label")),
                       suffix=profile_text(value.suffix, patch.get("suffix")),
                       special_value_text=profile_text(value.special_value_text, patch.get("special")))

    order = {key: index for index, key in enumerate(custom.get("parameter_order", ()))}
    params = sorted(spec.parameters, key=lambda item: order.get(item.key, len(order)))
    spec = replace(spec, title=profile_text(spec.title, custom.get("title")),
                   group=custom.get("group", spec.group), inputs=relabel(spec.inputs, "inputs"),
                   outputs=relabel(spec.outputs, "outputs"), parameters=tuple(map(parameter, params)))
    return replace(definition, spec=spec, order=custom.get("order", definition.order),
                   family=profile_text(definition.family, custom.get("family")),
                   preset=profile_text(definition.preset, custom.get("preset")))
