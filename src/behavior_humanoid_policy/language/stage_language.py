from __future__ import annotations

from collections.abc import ItemsView
from functools import lru_cache
import itertools
import json
from pathlib import Path
import re
from typing import Any

from ..data.schema import LANGUAGE_VERSION, language_version_problem
from ..paths import PACKAGE_ROOT

DEFAULT_CATALOG_ROOT = PACKAGE_ROOT / "stage_language_catalog"
NAMES_FILE = "object_names.json"
PLACEHOLDER = re.compile(r"\{([a-z][a-z0-9_]*)(?:#(\*))?\}")
Bindings = dict[str, str | list[str]]


class StageLanguageError(ValueError):
    pass


def placeholders(text: str) -> list[tuple[str, str | None]]:
    return list(dict.fromkeys(m.groups() for m in PLACEHOLDER.finditer(text)))


def has_roles(catalog: dict) -> bool:
    return bool(catalog.get("roles"))


def slot_category(slot: str) -> tuple[str, int]:
    category, instance = slot.rsplit("_", 1)
    return category, int(instance)


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError) as exc:
        raise StageLanguageError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise StageLanguageError(f"{path}: expected an object")
    return data


def load_names(root: Path) -> dict:
    path = root / NAMES_FILE
    names = _read(path)
    try:
        if names["schema_version"] != 3:
            raise ValueError("unsupported name table version")
        for category, assets in names["categories"].items():
            if not assets or len(set(assets)) != len(assets):
                raise ValueError(f"{category}: expected unique assets")
            for asset in assets:
                label = names["assets"][asset]["name"]
                if not isinstance(label, str) or not label.strip() or "{" in label or "}" in label:
                    raise ValueError(f"{asset}: invalid display name")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise StageLanguageError(f"{path}: {exc}") from exc
    return names


def load_catalog(root: Path, task_name: str) -> dict:
    if not isinstance(task_name, str) or not re.fullmatch(r"[a-z0-9_]+", task_name):
        raise StageLanguageError(f"Invalid task name {task_name!r}")
    path = root / task_name / "language.json"
    catalog = _read(path)
    try:
        if catalog["task_name"] != task_name or catalog["catalog_schema_version"] != 3:
            raise ValueError("incorrect task or catalog version")
        text = catalog["instruction"]
        if not text.strip() or re.search(r"[{}]", PLACEHOLDER.sub("", text)):
            raise ValueError("invalid instruction or placeholder")
        if not catalog["goal_expression"]:
            raise ValueError("missing goal")
        roles = catalog.get("roles", {})
        keys = set()
        slots = set()
        for role, spec in roles.items():
            kind = spec["kind"]
            if kind not in ("single", "group", "list") or not spec["slots"]:
                raise ValueError(f"invalid role {role}")
            if kind == "group" and not spec["generic"].strip():
                raise ValueError(f"empty group name for {role}")
            keys.add((role, "*" if kind == "list" else None))
            for slot in spec["slots"]:
                if slot in slots or slot_category(slot)[1] < 1:
                    raise ValueError(f"invalid or repeated slot {slot}")
                slots.add(slot)
        if keys != set(placeholders(text)):
            raise ValueError("instruction and role definitions disagree")
        covered = set()
        for layout in catalog.get("allowed_slots", []):
            if not layout or len(set(layout)) != len(layout):
                raise ValueError("empty layout or duplicate slot")
            covered.update(layout)
            for role, spec in roles.items():
                active = set(layout).intersection(spec["slots"])
                if not active or (spec["kind"] == "single" and len(active) != 1):
                    raise ValueError(f"invalid slots for {role} in {layout}")
        if covered != slots:
            raise ValueError("allowed slots and roles disagree")
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise StageLanguageError(f"{path}: {exc}") from exc
    return catalog


def _assets(names: dict, slot: str) -> list[str]:
    category, _ = slot_category(slot)
    try:
        return names["categories"][category]
    except KeyError as exc:
        raise StageLanguageError(f"No assets listed for {slot}") from exc


def bind_objects(catalog: dict, names: dict, loaded_keys) -> Bindings:
    loaded = set(loaded_keys)
    matched = {}
    result = {}
    for role, spec in catalog.get("roles", {}).items():
        items = []
        for slot in spec["slots"]:
            _, number = slot_category(slot)
            candidates = [asset for asset in _assets(names, slot) if f"{asset}_{number}" in loaded]
            if len(candidates) > 1:
                raise StageLanguageError(f"{slot}: ambiguous loaded bodies {candidates}")
            if candidates:
                asset, = candidates
                body = f"{asset}_{number}"
                if body in matched:
                    raise StageLanguageError(f"{body} matches both {matched[body]} and {slot}")
                matched[body] = slot
                items.append(asset)
        if not items or (spec["kind"] == "single" and len(items) != 1):
            raise StageLanguageError(f"{catalog['task_name']}: invalid objects for {role}: {items}")
        result[role] = items[0] if spec["kind"] == "single" else items
    if result and not any(set(matched.values()) == set(layout) for layout in catalog["allowed_slots"]):
        raise StageLanguageError(f"{catalog['task_name']}: invalid slot combination {list(matched.values())}")
    return result


def name_list(names: list[str]) -> str:
    items = [f"the {name}" for name in sorted(names, key=str.casefold)]
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _phrase(spec: dict, names: dict, assets) -> str:
    try:
        labels = [names["assets"][asset]["name"] for asset in assets]
    except (KeyError, TypeError) as exc:
        raise StageLanguageError(f"Unknown or unnamed asset in {assets}") from exc
    if spec["kind"] == "list":
        return name_list(labels)
    if spec["kind"] == "group" and len(set(labels)) > 1:
        return spec["generic"]
    return labels[0]


def _options(spec: dict, layout: list[str], names: dict):
    return [_assets(names, s) for s in spec["slots"] if s in layout]


def _matches(items: list[str], options: list[list[str]]) -> bool:
    return len(items) == len(options) and any(
        all(asset in choices for asset, choices in zip(order, options))
        for order in itertools.permutations(items)
    )


def render_bound(text: str, catalog: dict, names: dict | None, bindings: Bindings | None) -> str:
    if text != catalog["instruction"]:
        raise StageLanguageError("Expected the catalog's full instruction")
    if not has_roles(catalog):
        return text
    roles = catalog["roles"]
    if not names or not bindings or bindings.keys() != roles.keys():
        raise StageLanguageError(f"{catalog['task_name']}: expected bindings for {list(roles)}")
    values = {}
    for role, spec in roles.items():
        bound = bindings[role]
        items = [bound] if spec["kind"] == "single" else bound
        if not isinstance(items, list) or not items or not all(isinstance(i, str) for i in items):
            raise StageLanguageError(f"{role}: invalid binding {bound!r}")
        values[role] = items
    if not any(all(_matches(values[role], _options(spec, layout, names)) for role, spec in roles.items())
               for layout in catalog["allowed_slots"]):
        raise StageLanguageError(f"{catalog['task_name']}: invalid role bindings {bindings}")
    phrases = {role: _phrase(spec, names, values[role]) for role, spec in roles.items()}
    return PLACEHOLDER.sub(lambda m: phrases[m[1]], text)


def _instructions(catalog: dict, names: dict):
    if not has_roles(catalog):
        yield catalog["instruction"]
        return
    for layout in catalog["allowed_slots"]:
        choices = {}
        for role, spec in catalog["roles"].items():
            choices[role] = {_phrase(spec, names, assets)
                             for assets in itertools.product(*_options(spec, layout, names))}
        for words in itertools.product(*choices.values()):
            phrases = dict(zip(choices, words))
            yield PLACEHOLDER.sub(lambda m: phrases[m[1]], catalog["instruction"])


@lru_cache(maxsize=1)
def _activity_index(root: Path) -> dict[str, str]:
    names = load_names(root)
    index = {}
    for path in sorted(root.glob("*/language.json")):
        activity = path.parent.name
        for text in _instructions(load_catalog(root, activity), names):
            if index.setdefault(text, activity) != activity:
                raise StageLanguageError(f"Ambiguous full instruction: {text!r}")
    return index


def catalog_instructions() -> ItemsView[str, str]:
    return _activity_index(DEFAULT_CATALOG_ROOT).items()


def activities_for(texts) -> dict[str, str]:
    index = _activity_index(DEFAULT_CATALOG_ROOT)
    result = {}
    for text in texts:
        if not isinstance(text, str) or text not in index:
            raise StageLanguageError(f"No matching full instruction in the Policy catalog for {text!r}")
        result[text] = index[text]
    return result


def _version(meta: Path) -> str:
    version = _read(meta / "info.json").get("codebase_version")
    if version not in ("v3.0", "v2.0", "v2.1", "bhp-xr1-v1"):
        raise StageLanguageError(f"{meta}: unsupported dataset version {version!r}")
    return version


def read_tasks(dataset: Path) -> list[str]:
    meta = Path(dataset) / "meta"
    if _version(meta) == "v3.0":
        import pandas as pd

        path = meta / "tasks.parquet"
        table = pd.read_parquet(path).sort_values("task_index")
        if table["task_index"].dtype.kind not in "iu":
            raise StageLanguageError(f"{path}: expected integer task_index")
        indices = table["task_index"].tolist()
        texts = list(table["task"] if "task" in table else table.index)
    else:
        path = meta / "tasks.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        indices = [row.get("task_index") for row in rows]
        texts = [row.get("task") for row in rows]
    if any(type(i) is not int for i in indices) or indices != list(range(len(texts))):
        raise StageLanguageError(f"{path}: task_index must be contiguous from 0")
    if not texts or not all(isinstance(t, str) and t.strip() for t in texts) or len(set(texts)) != len(texts):
        raise StageLanguageError(f"{path}: expected unique, nonempty instructions")
    return texts


def require_language_version(manifest: dict[str, Any], dataset: Path) -> None:
    problem = language_version_problem(manifest)
    if problem:
        raise StageLanguageError(f"{dataset}: {problem}")


def language_map(templates: dict, instructions: dict, tasks: list[str]) -> dict:
    index = {text: i for i, text in enumerate(tasks)}
    return {name: {"instruction": template, "task_indices": [index[t] for t in instructions[name]]}
            for name, template in templates.items()}


def _language(root: Path, tasks: list[str], manifest: dict) -> dict:
    instructions = {}
    for text, activity in activities_for(tasks).items():
        instructions.setdefault(activity, []).append(text)
    templates = {name: load_catalog(DEFAULT_CATALOG_ROOT, name)["instruction"] for name in instructions}
    mapping = language_map(templates, instructions, tasks)
    if manifest:
        require_language_version(manifest, root)
        if manifest.get("language") != mapping:
            raise StageLanguageError(f"{root}: manifest language disagrees with the full instructions")
    return dict(map=mapping, tasks=tasks)


def standard_language(source) -> dict:
    return _language(source.root, source.tasks, source.manifest)


def dataset_language(dataset: Path) -> dict:
    dataset = Path(dataset)
    if _version(dataset / "meta") == "v3.0":
        from ..data.lerobot_v3 import LeRobotV3Source

        return LeRobotV3Source(dataset).language
    manifest = _read(dataset / "conversion_manifest.json")
    require_language_version(manifest, dataset)
    view = _language(dataset, read_tasks(dataset), manifest)
    for entry in manifest["episodes"]:
        task = entry.get("activity")
        row = entry.get("task_index")
        if type(row) is not int or row not in view["map"].get(task, {}).get("task_indices", []):
            raise StageLanguageError(f"{dataset}: invalid task index {row!r} for {task!r}")
    return view


def publish_language(source, manifest: dict) -> None:
    manifest.update(language_version=LANGUAGE_VERSION, language=source.language["map"],
                    language_source="tasks.parquet")
