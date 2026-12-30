# Task language

pi0.5, GR00T, Psi0, XR1 and DreamZero use one full instruction per episode.
ACT and Diffusion ignore text.

## Training

Each frame's `task_index` selects a row in `meta/tasks.parquet`. The index
stays constant within an episode. Two episodes of the same task can have
different instructions if they involve different objects. Training uses
the text in that row and checks it against the
[task catalogs](../src/behavior_humanoid_policy/stage_language_catalog).

## Rollout

After reset, the evaluator reads `instruction` from the current Policy
catalog for the task. Editing the catalog changes future rollouts.
For a template with object roles, it checks the live goal and matches the
loaded object IDs to a combination of slots allowed by the catalog. It then
fills the template once. The [policy](rollout.md#what-the-policy-sees)
receives the same instruction throughout the trial.

- A single object takes its English name from `object_names.json`.
- A list of objects in the same role uses alphabetical order by English name,
  ignoring case and keeping duplicates. The order gives no priority to any object.
- A group uses the shared name when all objects have the same name. A mixed
  group uses the term defined in the catalog, such as `vegetables` for
  `make_soup` or `produce` for `load_produce_from_cold_storage_to_shelf`.

Missing names, ambiguous matches and invalid combinations stop evaluation.
The evaluator never substitutes a task ID or accepts a prompt override.

This release replaces the position-based ordering in Table 7 of the paper
with alphabetical order and leaves simulator stage scoring unchanged.
