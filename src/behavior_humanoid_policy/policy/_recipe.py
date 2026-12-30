"""YAML-backed training defaults. Inference can import the registry without PyYAML."""

from __future__ import annotations

import math
import re
from dataclasses import Field, field
from functools import cached_property, partial
from importlib.resources import files
from types import UnionType
from typing import Any, ClassVar, Literal, get_args, get_origin, get_type_hints

from .._yaml import load_yaml


def _typed(value: Any, kind: Any, key: str) -> Any:
    args = get_args(kind)
    if get_origin(kind) is UnionType and type(None) in args:
        if value is None:
            return None
        kind = next(arg for arg in args if arg is not type(None))
        args = get_args(kind)

    if get_origin(kind) is tuple and isinstance(value, list):
        if args[-1] is Ellipsis:
            args = (args[0],) * len(value)
        if len(value) == len(args):
            return tuple(_typed(v, t, key) for v, t in zip(value, args))
    elif get_origin(kind) is Literal:
        if value in args:
            return value
    elif kind is float:
        # PyYAML treats scientific notation such as 1e-5 as a string.
        if isinstance(value, str) and re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)[eE][+-]?\d+", value):
            value = float(value)
        if type(value) in (int, float) and math.isfinite(value):
            return float(value)
    elif type(value) is kind:
        return value
    raise ValueError(f"{key}: expected {kind}, got {value!r}")


class Recipe:
    def __init__(self, package: str, schema: dict[str, Any]):
        self.package = package
        self.schema = schema

    @cached_property
    def values(self) -> dict[str, dict[str, Any]]:
        path = files(self.package).joinpath("train.yaml")
        data = load_yaml(path)
        if not isinstance(data, dict) or set(data) != {"training", "multitask", "constructor"}:
            raise ValueError(f"{path}: expected training, multitask and constructor mappings")
        for section, settings in data.items():
            if not isinstance(settings, dict):
                raise ValueError(f"{path}: {section} must be a mapping")
            if section == "training":
                missing = self.schema.keys() - settings.keys()
                if missing:
                    raise ValueError(f"{path}: missing training keys {sorted(missing)}")
            for key, value in settings.items():
                name = f"{path}: {section}.{key}"
                if key not in self.schema:
                    raise ValueError(f"{name}: unknown field")
                if key in {"resume", "resume_from"} and value is not None:
                    raise ValueError(f"{name}: keep null and pass the checkpoint on the command line")
                settings[key] = _typed(value, self.schema[key], name)
        return data

    def default(self, name: str) -> Any:
        return self.values["constructor"].get(name, self.values["training"][name])


def recipe_defaults(cls):
    """Give the frozen dataclass lazy defaults for its own and inherited training fields."""
    schema = {}
    recipe = Recipe(cls.__module__.rpartition(".")[0], schema)
    cls.RECIPE = recipe
    hints = get_type_hints(cls)
    for name, kind in hints.items():
        if get_origin(kind) is ClassVar:
            continue
        item = vars(cls).get(name)
        if isinstance(item, Field) and not item.init:
            continue
        schema[name] = kind
        metadata = item.metadata if isinstance(item, Field) else None
        setattr(cls, name, field(default_factory=partial(recipe.default, name), metadata=metadata))
    cls.__annotations__ = hints
    return cls
