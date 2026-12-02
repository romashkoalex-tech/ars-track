"""Application text. Keep formatting arguments separate from translatable copy."""

from numbers import Real
from string import Formatter

from .translations import ENGLISH
from .ui_profile import ProfileText, current_profile


LANGUAGES = ("ru", "en")
_language = "ru"


class _RussianFormatter(Formatter):
    punctuation = str.maketrans(",.", "\u00a0,")

    def format_field(self, value, format_spec):
        text = super().format_field(value, format_spec)
        return text.translate(self.punctuation) if isinstance(value, Real) else text


_russian_format = _RussianFormatter().format


class UserText(str):
    """An author-supplied display name, even when it matches an application caption."""


def set_language(language: str) -> None:
    global _language
    if language not in LANGUAGES:
        raise ValueError(f"Unknown interface language: {language}")
    _language = language


def caption(source: str, language: str) -> str:
    if isinstance(source, UserText):
        return str(source)
    if isinstance(source, ProfileText):
        if language in source.translations:
            return source.translations[language]
        return caption(source.original or str(source), language)
    overrides = current_profile().get("texts", {}).get(source, {})
    return overrides.get(language, ENGLISH.get(source, source) if language == "en" else source)


def tr(source: str, *values) -> str:
    if isinstance(source, UserText):
        return str(source)
    template = caption(source, _language)
    if not values:
        return template
    values = tuple(value.render() if isinstance(value, Message) else value for value in values)
    return template.format(*values) if _language == "en" else _russian_format(template, *values)


def pixel(value: float | None) -> str:
    return tr("{0:.2f} px", value) if value is not None else "—"


class Message(str):
    """A normal string for logs and CLI callers, retaining its source for live UI translation."""

    def __new__(cls, source: str, *values):
        values = tuple(error_text(value) if isinstance(value, BaseException) else value for value in values)
        message = super().__new__(cls, tr(source, *values))
        message.source = source
        message.values = values
        return message

    def render(self) -> str:
        return tr(self.source, *self.values)


def error_text(exc: BaseException) -> str:
    if len(exc.args) == 1 and isinstance(exc.args[0], Message):
        return exc.args[0]
    return str(exc) or type(exc).__name__


def render_text(text: str) -> str:
    """Resolve a stored application message at display time; keep external and user text verbatim."""
    return text.render() if isinstance(text, Message) else str(text)
