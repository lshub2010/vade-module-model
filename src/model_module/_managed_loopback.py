"""Validator for operator-reviewed, credential-free local Model settings.

This module has no launcher, file reader, environment fallback, network probe or
registration hook. Validation is not an authorization or a readiness signal.
Only the trusted D112 host bootstrap may supply the approved bytes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re

_MAX_BYTES = 1024
_MAX_MODEL_CHARS = 128
_ENDPOINT = re.compile(r"http://(?:127\.0\.0\.1|\[::1\]):([1-9][0-9]{0,4})/v1")
_SEGMENT = r"[A-Za-z0-9][A-Za-z0-9_.:-]*"
_MODEL = re.compile(rf"{_SEGMENT}(?:/{_SEGMENT})?")
_KEYS = {"format", "base_url", "model_name"}


class LoopbackSettingsError(ValueError):
    """Invalid input. Messages intentionally never include supplied text."""


@dataclass(frozen=True, slots=True)
class LoopbackSettings:
    base_url: str = field(repr=False)
    model_name: str = field(repr=False)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise LoopbackSettingsError("Duplicate field in loopback settings")
    return result


def parse_loopback_settings(raw: bytes) -> LoopbackSettings:
    """Parse one UTF-8 format-1 settings object; no defaults or normalization."""
    if type(raw) is not bytes or not 1 <= len(raw) <= _MAX_BYTES:
        raise LoopbackSettingsError("Invalid loopback settings size or input type")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise LoopbackSettingsError("Invalid loopback settings JSON") from None
    if (
        type(value) is not dict
        or set(value) != _KEYS
        or type(value["format"]) is not int
        or value["format"] != 1
    ):
        raise LoopbackSettingsError("Invalid loopback settings fields or format")
    base_url, model_name = value["base_url"], value["model_name"]
    endpoint = _ENDPOINT.fullmatch(base_url) if type(base_url) is str else None
    if endpoint is None or int(endpoint[1]) > 65535:
        raise LoopbackSettingsError("Loopback settings require a literal local HTTP v1 endpoint and port")
    if type(model_name) is not str or len(model_name) > _MAX_MODEL_CHARS or not _MODEL.fullmatch(model_name):
        raise LoopbackSettingsError("Loopback settings require an explicit valid model name")
    return LoopbackSettings(base_url=base_url, model_name=model_name)
