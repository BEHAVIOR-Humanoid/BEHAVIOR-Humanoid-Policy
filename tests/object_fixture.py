from __future__ import annotations

from behavior_humanoid_policy.language.stage_language import (
    DEFAULT_CATALOG_ROOT, load_catalog, load_names, render_bound, slot_category,
)

NAMES = load_names(DEFAULT_CATALOG_ROOT)


def bindings_for(task: str, assets: dict | None = None) -> dict:
    catalog = load_catalog(DEFAULT_CATALOG_ROOT, task)
    bindings = {}
    for role, spec in catalog.get("roles", {}).items():
        slots = [s for s in spec["slots"] if s in catalog["allowed_slots"][0]]
        choices = [NAMES["categories"][slot_category(slot)[0]][0] for slot in slots]
        bindings[role] = choices[0] if spec["kind"] == "single" else choices
    bindings.update(assets or {})
    return bindings


def rendered_instruction(task: str, assets: dict | None = None) -> str:
    catalog = load_catalog(DEFAULT_CATALOG_ROOT, task)
    return render_bound(catalog["instruction"], catalog, NAMES, bindings_for(task, assets))
