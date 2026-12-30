# Datasets

The LeRobot v3.0 release contains 10,000 demonstrations across five scenes.
House, Office, Restaurant, Supermarket, and Warehouse each have ten tasks
with 200 demonstrations per task.

## Prepare a local dataset for training

If you already have the data, skip the download.

```bash
hf download Stanford-Behavior-Humanoid/BEHAVIOR-Humanoid --repo-type dataset --revision main --include "Office/make_coffee/*" --local-dir ./behavior-humanoid
```

Pass the directory for your download to [`bhp-train`](../README.md#policy-training).
If you used `./bh`, replace `./behavior-humanoid` with your download directory.

| Training data | `hf download` filter | `bhp-train --dataset` |
| --- | --- | --- |
| Single task | `--include "Office/make_coffee/*"` | `./behavior-humanoid/Office/make_coffee` |
| Entire scene | `--include "Office/*"` | `./behavior-humanoid/Office` |
| Full dataset | Omit `--include` | `./behavior-humanoid` |

Training uses only the tasks you downloaded under the selected directory.
Download all 50 tasks to train on the full dataset. Finish each download before training.
Each task needs `meta/{info.json,stats.json,tasks.parquet,episodes/}`, `data/`, and `videos/`.

To prefetch one task on Slurm, run this from the policy checkout. Use the
printed `SNAPSHOT_PATH` as `--dataset`. The download follows `main` by default.
Set `DATASET_REVISION` to a commit SHA to reproduce a specific download.

```bash
mkdir -p logs
DATASET_REPO_ID=Stanford-Behavior-Humanoid/BEHAVIOR-Humanoid \
DATASET_TASK=Warehouse/catch_falling_box_from_shelf \
sbatch slurm/sbatch_prefetch_dataset.sh
```

### Dataset cache

If your download includes per-stage prompts, use a fresh full-task dataset.
Rebuild any manual conversions. Let `bhp-train` create fresh merges and
conversions instead of passing an old cache directory as `--dataset`.

`bhp-train` caches merges and conversions in `$XDG_CACHE_HOME/bhp/datasets` or `~/.cache/bhp/datasets`.
To change the location, set `BHP_DATASET_CACHE` to a directory outside the input dataset.
Merges use hard links when possible. A cache on another filesystem requires a copy of the videos.
GR00T and DreamZero share a cached conversion for the same input and options.
Reserve space for the derived videos. Changes to the source files select a fresh cache.
Use `--dry-run` to preview paths without writing anything.

### Optional manual preparation

Use `bhp-dataset` on a single or merged task root to choose a specific conversion
directory. The table shows when this command needs `--output-dir`.

| `--policy` | Dataset for [`bhp-train`](training.md) | `--output-dir` |
|---|---|---|
| `act`, `diffusion`, `pi05` | The original v3.0 directory | Omit |
| `gr00t`, `dreamzero` | GR00T v2.1 | New directory |
| `psi0` | Psi0 v2.0 with separate action columns | New directory |
| `xr1` | Packed XR1 episodes | New directory |

For ACT, check the metadata and use the input in place. The last line prints a
`bhp-train --dry-run` command you can use after the dataset is ready.
For real training, [create a fresh run directory](training.md#launch-directly).

```bash
v3="$PWD/behavior-humanoid/Office/make_coffee"
bhp-dataset --policy act --dataset "$v3"
```

For a derived format, choose a new directory outside the input tree. Preview the
paths with `--dry-run`, then repeat the command without it to write the dataset.

```bash
out="$PWD/derived/gr00t/Office/make_coffee"
bhp-dataset --policy gr00t --dataset "$v3" --output-dir "$out" --dry-run
bhp-dataset --policy gr00t --dataset "$v3" --output-dir "$out"
```

The preview checks metadata and task indices without decoding videos.
Both `bhp-dataset` and `bhp-train` check videos during conversion. If an
episode fails, conversion stops without creating a partial dataset.
`bhp-dataset` never downloads data or replaces an existing output.

- GR00T and DreamZero can share one conversion. To reuse the result above, run
  `bhp-train --policy dreamzero --dataset "$out" --dry-run` to preview training.
- Psi0 uses all episodes by default (`val_fraction=0`) and ignores any old
  `<output-dir>_val` directory. To split off 10% of the episodes, run
  `bhp-convert-psi0 --input "$v3" --output /path/to/new/psi0 --val_fraction 0.1`.
  Set `PSI0_HOLDOUT_VAL=1` when training to exclude the validation episodes.
- XR1 uses 50 Hz, 224×224 video and one instruction per episode.
  `frame_index` counts the frames in the released episode.

## Layout

For one task, point `--dataset` at the directory that contains `meta/info.json`.
For a scene, pass the directory that contains the tasks. To train across scenes,
pass the dataset root that contains the scene directories.

```text
behavior-humanoid/
  Office/
    make_coffee/
      meta/
      data/
      videos/
```

Downloaded and merged v3.0 datasets contain only standard LeRobot files.
Each native conversion keeps `conversion_manifest.json` in its own output directory.

The converters in `policy/<p>/convert.py` preserve the v3.0 row selection,
action shift and episode instructions. They copy encoded video packets without
re-encoding.

## What a frame holds

The standard export runs at 50 Hz. Check `fps` in `meta/info.json` for the
rate of your dataset.

| Field | Values | Contents |
| --- | ---: | --- |
| `observation.state` | 48 | Body joints (29), left and right hand joints (7 each), neck joints (2) and projected gravity (3) |
| `action` | 80 | SONIC body latent (64), left and right hand targets (7 each) and neck targets (2) |

With the default `action_shift` of 1, row t holds the command recorded at
row t+1. The export drops the last row.

Every frame in an episode has the same `task_index`. It selects the
[full instruction](stage_language.md) in `meta/tasks.parquet`. ACT and
Diffusion ignore text.

## Cameras

Each LeRobot v3.0 episode has four synchronized 224×224 RGB views. All
trainers use three in order, `observation.images.left`,
`observation.images.wrist_left` and `observation.images.wrist_right`.
The dataset also preserves the right eye (`observation.images.right`).
A missing wrist video feature stops training or conversion.

ACT, Diffusion and pi0.5 read the three views directly. GR00T and DreamZero
share a three-video conversion. Psi0 calls the left eye `egocentric` and XR1
calls it `ego`. Rollout reads camera requirements from the checkpoint.

## Multi-task datasets

For a scene or dataset root, `bhp-train` merges local tasks in sorted path order.
The inputs must have matching frame rates and feature schemas.

To train on a subset of the downloaded tasks, merge just those tasks into a new
directory outside the download. Pass the result to `bhp-train --dataset`.

```bash
python -m behavior_humanoid_policy.data.merge \
  --input ./behavior-humanoid/Office/load_paper_to_printer \
  --input ./behavior-humanoid/Office/make_coffee \
  --output ./merged/office --if-stale
```

[`data/merge.py`](../src/behavior_humanoid_policy/data/merge.py) preserves input
order, remaps `task_index` by instruction text and recomputes numeric quantiles
across all frames. It writes the same v3.0 layout as a single task. Videos use hardlinks
when available and copies otherwise. Use `--copy` for independent files.
`--if-stale` tracks the ordered inputs in the external cache. Use a fresh output
if you no longer have the cache record.

An activity may have several instructions. The launcher matches them against
the bundled [task catalogs](stage_language.md) to select the multi-task recipe.
