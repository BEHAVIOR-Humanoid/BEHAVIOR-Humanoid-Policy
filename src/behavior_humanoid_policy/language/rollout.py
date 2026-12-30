from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from .stage_language import (
    DEFAULT_CATALOG_ROOT, StageLanguageError, bind_objects, has_roles, load_catalog, load_names,
    placeholders, render_bound,
)


def task_instruction(env) -> str:
    task = getattr(env, 'bhddl_activity', None)
    if not isinstance(task, str) or not task or Path(task).name != task:
        raise StageLanguageError('Expected a rollout activity after reset')
    catalog = load_catalog(DEFAULT_CATALOG_ROOT, task)
    text = catalog['instruction']
    if has_roles(catalog):
        if loaded_goal(env) != catalog['goal_expression']:
            raise StageLanguageError(f'{task}: missing or mismatched simulator goal')
        read = getattr(env, 'loaded_objects', None)
        if not callable(read):
            raise StageLanguageError(f'{task}: simulator must provide loaded_objects()')
        bodies = read()
        if not isinstance(bodies, Mapping) or not all(isinstance(key, str) for key in bodies):
            raise StageLanguageError(f'{task}: expected a mapping of loaded body names')
        names = load_names(DEFAULT_CATALOG_ROOT)
        bindings = bind_objects(catalog, names, bodies.keys())
        text = render_bound(text, catalog, names, bindings)
    if not text.strip() or placeholders(text):
        raise StageLanguageError(f'{task}: incomplete full-task instruction')
    return text


def loaded_goal(env):
    """The goal of the BHDDL problem the simulator loaded, written as a catalog's
    ``goal_expression`` is (one top-level expression; several are their conjunction), or
    None when the simulator does not expose its parsed problem (``TaskEnv._conditions``)."""
    goal = getattr(getattr(env, '_conditions', None), 'goal_conditions', None)
    if not isinstance(goal, (list, tuple)) or not goal:
        return None
    goal = json.loads(json.dumps(list(goal)))
    return goal[0] if len(goal) == 1 else ['and', *goal]


def is_object_symbol(token) -> bool:
    """Whether a goal token names an object or an object type (``grocery.n.01_1``,
    ``hld_grocery.n.01``): BHDDL writes every one with ``.n.``. A quantifier's variable
    (``?grocery.n.01``) is not one, even with ``.n.`` in it: it must match as written."""
    return isinstance(token, str) and '.n.' in token and not token.startswith('?')


# BHDDL f1b03b5 renamed predicates. Compare old checkpoint catalogs without rewriting them.
_PREDICATE_RENAMES = {
    ('attach', 'attached'), ('tape', 'taped'), ('close', 'closed'),
    ('scan', 'scanned'), ('grab', 'grasped'),
}


def unify_goal(expected, live) -> dict:
    """``{catalog symbol: live symbol}``: ``expected`` (a catalog's ``goal_expression``) and
    ``live`` (the goal of the problem the simulator parsed, as ``loaded_goal`` writes it) unified.

    The two must have the same tree. Apart from known predicate renames, only an object symbol
    (:func:`is_object_symbol`) may stand for another one: each catalog symbol for one live
    symbol wherever it appears, and no two catalog symbols for the same live one. Literal
    equality is the identity map. Anything else refuses (StageLanguageError) with where the
    goals part."""
    mapping: dict = {}

    def where(path):
        return 'goal' + ''.join(f'[{i}]' for i in path)

    def walk(a, b, path):
        if isinstance(a, list) or isinstance(b, list):
            if not (isinstance(a, list) and isinstance(b, list)):
                raise StageLanguageError(f'{where(path)}: {json.dumps(a)} against {json.dumps(b)}')
            if len(a) != len(b):
                raise StageLanguageError(f'{where(path)}: {len(a)} terms against {len(b)} '
                                         f'({json.dumps(a)[:120]} against {json.dumps(b)[:120]})')
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, path + [i])
            return
        if path and path[-1] == 0 and (a, b) in _PREDICATE_RENAMES:
            return
        if is_object_symbol(a) and is_object_symbol(b):
            if mapping.setdefault(a, b) != b:
                raise StageLanguageError(f'{where(path)}: {a} stands for {mapping[a]} elsewhere, here for {b}')
            return
        if a != b:
            raise StageLanguageError(f'{where(path)}: {json.dumps(a)} against {json.dumps(b)}')

    walk(expected, live, [])
    inverse: dict = {}
    for a, b in mapping.items():
        if inverse.setdefault(b, a) != a:
            raise StageLanguageError(f'{inverse[b]} and {a} both stand for {b}: the map is not one to one')
    return mapping


def goal_map(env, catalog, whose="the task catalog") -> dict | None:
    goal, expected = loaded_goal(env), catalog.get('goal_expression')
    if goal is None or expected is None:
        return None
    try:
        return unify_goal(expected, goal)
    except StageLanguageError as exc:
        problem = getattr(getattr(env, '_conditions', None), 'definition', None)
        raise StageLanguageError(
            f"{catalog['task_name']}: the simulator's goal (BHDDL problem {problem}) differs from the "
            f"one {whose} was written for "
            f"({(catalog.get('source') or {}).get('definition_path')}) beyond renaming its objects one "
            f'to one: {exc}') from exc


def renamed(mapping) -> dict:
    """The entries of a goal map that rename a symbol (what trial.json records as ``goal_map``)."""
    return {a: b for a, b in (mapping or {}).items() if a != b}
