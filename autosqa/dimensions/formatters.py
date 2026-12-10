"""Event-line templates and the target formatters registered in ``FORMATTERS``.

Every line an event dimension writes — the stage-1 target line and the line
shown in the describer's ``[Data]`` block — is a *line template*: a plain
:meth:`str.format` string over the event's fields (see
:func:`autosqa.dimensions.events.event_fields`)::

    "{type} ({start:.1f}s–{end:.1f}s): {label}, SNR {snr:.1f} dB"

Every placeholder must have a value: one that is missing (``None``, an empty
string, NaN, or absent from the event) raises
:class:`~autosqa.dimensions.spec.MissingValue`. A dimension whose events never
carry a field simply leaves it out of its template (the distortion template has
no SNR part). Placeholders are plain field names with an optional conversion
and format spec (``{snr:.1f}``); literal braces are written ``{{`` and ``}}``;
every other character, square brackets included, is literal.

One *target formatter* is registered: ``template`` renders ``target.line`` as
is. A formatter is a callable ``(fields, params) -> str`` where ``params`` is
the dimension's ``target`` mapping. A formatter that reads ``params["line"]``
is marked with :func:`line_formatter`, which makes the loader require
``target.line``; a formatter without the mark composes its line itself and
``target.line`` is optional.
"""

from __future__ import annotations

import string
from collections.abc import Callable, Mapping
from typing import Any

from autosqa.core.errors import ConfigError, ContractError
from autosqa.core.registry import FORMATTERS
from autosqa.dimensions.spec import MissingValue, is_missing

__all__ = [
    "Formatter",
    "line_formatter",
    "needs_line",
    "parse_template",
    "render_line",
    "template_formatter",
    "template_placeholders",
]

Formatter = Callable[[Mapping[str, Any], Mapping[str, Any]], str]


def line_formatter(fn: Formatter) -> Formatter:
    """Mark ``fn`` as rendering ``params["line"]``; the loader then requires ``target.line``."""
    fn.needs_line = True  # type: ignore[attr-defined]
    return fn


def needs_line(fn: Any) -> bool:
    """Whether a formatter was marked with :func:`line_formatter`."""
    return bool(getattr(fn, "needs_line", False))


_FORMATTER = string.Formatter()

# Token shapes produced by parse_template
_LIT, _FIELD = "lit", "field"


def parse_template(template: str, *, where: str = "template") -> list[tuple]:
    """Tokenise a line template; raise :class:`ConfigError` when it is malformed.

    Tokens are ``("lit", text)`` and ``("field", name, conversion, format_spec)``.
    Field names must be plain identifiers (no attribute or index access, no
    auto-numbering) and format specs may not contain nested fields.
    """
    if not isinstance(template, str):
        raise ConfigError(f"{where} must be a string, got {type(template).__name__}")
    try:
        parsed = list(_FORMATTER.parse(template))
    except ValueError as exc:
        raise ConfigError(f"{where} {template!r} is malformed: {exc}") from exc

    tokens: list[tuple] = []
    for literal, field_name, format_spec, conversion in parsed:
        if literal:
            tokens.append((_LIT, literal))
        if field_name is not None:
            if not field_name or not field_name.isidentifier():
                raise ConfigError(
                    f"{where} {template!r}: placeholder '{{{field_name}}}' must be a plain field name "
                    "(no attribute access, indexing or auto-numbering)"
                )
            if format_spec and "{" in format_spec:
                raise ConfigError(f"{where} {template!r}: nested placeholders in a format spec are not supported")
            tokens.append((_FIELD, field_name, conversion, format_spec or ""))
    return tokens


def template_placeholders(template: str, *, where: str = "template") -> list[str]:
    """Placeholder names used by ``template``, in order of first appearance."""
    names: list[str] = []
    for tok in parse_template(template, where=where):
        if tok[0] == _FIELD and tok[1] not in names:
            names.append(tok[1])
    return names


def render_line(template: str, fields: Mapping[str, Any], *, where: str = "line") -> str:
    """Render ``template`` over ``fields``.

    Raises :class:`MissingValue` for a placeholder without a value,
    :class:`ContractError` when a value cannot be formatted with its format spec
    (a string where ``:.1f`` expects a number), and :class:`ConfigError` when the
    template itself is malformed.
    """
    out: list[str] = []
    for tok in parse_template(template, where=where):
        if tok[0] == _LIT:
            out.append(tok[1])
            continue
        name, conversion, format_spec = tok[1], tok[2], tok[3]
        value = fields.get(name)
        if name not in fields or is_missing(value):
            raise MissingValue(name, f"placeholder '{{{name}}}' of {where} {template!r} has no value")
        try:
            if conversion:
                value = _FORMATTER.convert_field(value, conversion)
            out.append(_FORMATTER.format_field(value, format_spec))
        except (TypeError, ValueError) as exc:
            raise ContractError(
                f"{where} {template!r}: cannot render '{{{name}:{format_spec}}}' with {value!r}: {exc}"
            ) from exc
    return "".join(out)


@FORMATTERS.register("template")
@line_formatter
def template_formatter(fields: Mapping[str, Any], params: Mapping[str, Any]) -> str:
    """Render ``params["line"]`` over the event fields."""
    return render_line(params["line"], fields, where="target line")
