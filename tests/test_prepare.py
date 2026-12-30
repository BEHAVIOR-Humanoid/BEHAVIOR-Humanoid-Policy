"""Public v3 tasks, scene preparation and native caches on real LeRobot fixtures."""
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from behavior_humanoid_policy import dataset, train
from behavior_humanoid_policy.data.lerobot_v3 import LeRobotV3Source
from behavior_humanoid_policy.data.prepare import prepare
from behavior_humanoid_policy.language import stage_language
from behavior_humanoid_policy.language.stage_language import StageLanguageError, dataset_language
from behavior_humanoid_policy.policy import TRAINING_CONFIGS, dataset_format
from behavior_humanoid_policy.policy._shared import dataset_is_multitask, dataset_total_frames
from v3_fixture import write_v3


def published(path, task, frames):
    root = write_v3(path, task, [range(frames)], img_size=224)
    expected = dataset_language(root)
    (root / "conversion_manifest.json").unlink()
    (root / "meta/stats_provenance.json").unlink()
    assert dataset_language(root) == expected
    return root


@pytest.fixture
def task(tmp_path, monkeypatch):
    monkeypatch.setenv("BHP_DATASET_CACHE", str(tmp_path / "cache"))
    return published(tmp_path / "scene/checkout", "checkout_grocery_at_checkout_counter", 14)


def snapshot(root):
    return [(p, p.stat().st_mtime_ns) for p in sorted(root.rglob("*"))]


def test_all_launchers_read_a_task_and_a_scene_without_creating_outputs(task, tmp_path):
    published(task.parent / "mop", "mop_supermarket_floor", 6)
    before = snapshot(tmp_path)
    assert not dataset_is_multitask(task)
    assert dataset_is_multitask(task.parent)
    for policy in TRAINING_CONFIGS:
        for root in (task, task.parent):
            args = ["--policy", policy, "--dataset", str(root), "--dry-run"]
            out = ["--output-dir", str(tmp_path / "output")]
            if root == task:
                dataset.main(args + (out if dataset_format(policy) != "lerobot" else []))
            train.main(args + out + ["--steps", "10000"])
    assert before == snapshot(tmp_path)
    with pytest.raises(SystemExit) as error:
        train.main(["--policy", "dreamzero", "--dataset", str(task), "--dry-run", "--language", "substage"])
    assert error.value.code == 2


def test_download_root_plans_and_reuses_a_merge_in_path_order(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BHP_DATASET_CACHE", str(tmp_path / "cache"))
    root = tmp_path / "download"
    mop = published(root / "Supermarket/mop", "mop_supermarket_floor", 6)
    assert prepare(root, "act") == mop
    assert not dataset_is_multitask(root)
    published(root / "Supermarket/checkout", "checkout_grocery_at_checkout_counter", 14)
    published(root / "Office/coffee", "make_coffee", 24)
    for unrelated in (".cache/copy", "Office/.cache", "backup/Office/coffee"):
        meta = root / unrelated / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text('{"total_frames": 999}')

    assert dataset_is_multitask(root)
    assert dataset_total_frames(root) == 44
    before = snapshot(tmp_path)
    train.main(["--policy", "act", "--dataset", str(root), "--output-dir", str(tmp_path / "runs/all/train"),
                "--epochs", "1", "--num-gpus", "1", "--batch-size", "2", "--dry-run"])
    command = capsys.readouterr().out
    recipe = TRAINING_CONFIGS["act"].defaults_for(multitask=True)
    assert "--steps 22 " in command
    assert f"--save_freq {recipe.save_freq}" in command
    assert snapshot(tmp_path) == before

    merged = prepare(root, "act")
    assert merged.is_relative_to(tmp_path / "cache")
    assert f"--dataset.root {merged} " in command
    assert [episode.source["activity"] for episode in LeRobotV3Source(merged)] == [
        "make_coffee", "checkout_grocery_at_checkout_counter", "mop_supermarket_floor",
    ]
    cached = snapshot(merged)
    assert prepare(merged, "act") == prepare(root, "pi05") == merged
    assert snapshot(merged) == cached


def test_download_root_rejects_mixed_layouts_but_a_direct_task_wins(task, tmp_path):
    shutil.copytree(task, task.parent / "other_scene/another_task")
    with pytest.raises(ValueError):
        prepare(task.parent, "act")
    assert not (tmp_path / "cache").exists()

    nested = task / "backup/meta"
    nested.mkdir(parents=True)
    (nested / "info.json").write_text("{}")
    assert prepare(task, "act") == task


def test_scene_and_conversions_cache_outside_inputs(task, tmp_path):
    published(task.parent / "mop", "mop_supermarket_floor", 6)
    before = snapshot(task.parent)
    merged = prepare(task.parent, "act")
    assert prepare(task.parent, "pi05") == merged
    assert len(LeRobotV3Source(merged)) == 2
    assert dataset_is_multitask(merged)
    for policy in ("gr00t", "dreamzero", "psi0", "xr1"):
        output = prepare(task.parent, policy)
        assert output.is_relative_to(tmp_path / "cache")
        assert prepare(output, policy) == output
        assert dataset_language(output) == dataset_language(merged)
        cached = snapshot(output)
        assert prepare(task.parent, policy) == output
        assert snapshot(output) == cached
    assert prepare(task.parent, "gr00t") == prepare(task.parent, "dreamzero")
    assert before == snapshot(task.parent)
    (task / "meta/stats.json").touch()
    assert prepare(task.parent, "act", dry_run=True) != merged
    with patch.dict(os.environ, BHP_DATASET_CACHE=str(task / "cache")), pytest.raises(ValueError, match="outside"):
        prepare(task, "gr00t")


def test_missing_shard_and_unexpected_substage_column(task):
    import pyarrow as pa
    import pyarrow.parquet as pq

    data = next(task.glob("data/*/*.parquet"))
    table = pq.read_table(data)
    pq.write_table(table.append_column("substage_index", pa.array([-1] * len(table))), data)
    with pytest.raises(ValueError, match="substage_index"):
        prepare(task, "xr1", dry_run=True)
    data.unlink()
    with pytest.raises(FileNotFoundError, match="parquet"):
        LeRobotV3Source(task)


def test_ambiguous_instructions_never_use_the_task_directory(monkeypatch, tmp_path):
    root = stage_language.DEFAULT_CATALOG_ROOT
    with pytest.raises(StageLanguageError, match="No matching full instruction"):
        stage_language.activities_for(["Obsolete instruction"])
    shutil.copy(root / "object_names.json", tmp_path)
    catalog = stage_language.load_catalog(root, "make_coffee")
    for task in ("make_coffee", "other_coffee"):
        (tmp_path / task).mkdir()
        (tmp_path / task / "language.json").write_text(json.dumps({**catalog, "task_name": task}))
    monkeypatch.setattr(stage_language, "DEFAULT_CATALOG_ROOT", tmp_path)
    with pytest.raises(StageLanguageError, match="Ambiguous full instruction"):
        stage_language.activities_for([catalog["instruction"]])


def test_cache_failure_never_publishes_skipped_episodes(task):
    out = prepare(task, "gr00t", dry_run=True)
    with patch("behavior_humanoid_policy.policy.gr00t.convert.cut_episode_video", side_effect=OSError("broken")):
        with pytest.raises(OSError, match="broken"):
            prepare(task, "gr00t")
    assert not out.exists()


@pytest.mark.parametrize("policy", ["gr00t", "dreamzero", "psi0"])
def test_broken_second_episode_never_publishes_partial_data(policy, tmp_path, monkeypatch):
    import pandas as pd

    monkeypatch.setenv("BHP_DATASET_CACHE", str(tmp_path / "cache"))
    task = write_v3(tmp_path / "mop", "mop_supermarket_floor", [np.arange(3)] * 2)
    path = next(task.glob("meta/episodes/*/*.parquet"))
    episodes = pd.read_parquet(path)
    episodes.loc[1, "videos/observation.images.left/to_timestamp"] -= 1 / 50
    episodes.to_parquet(path, index=False)

    cached = prepare(task, policy, dry_run=True)
    with pytest.raises(ValueError):
        prepare(task, policy)
    assert not cached.exists()

    manual = tmp_path / "manual"
    with pytest.raises(SystemExit) as error:
        dataset.main(["--policy", policy, "--dataset", str(task), "--output-dir", str(manual)])
    assert error.value.code == 2
    assert not manual.exists()


def test_packed_frames_require_sequential_frame_indices(task):
    from behavior_humanoid_policy.policy.xr1.train_adapter import check_dataset

    packed = prepare(task, "xr1")
    path = packed / "data/episode_000000.npz"
    with np.load(path) as values:
        arrays = dict(values)
    check_dataset(packed)
    indices = arrays.pop("frame_index")
    np.savez_compressed(path, **arrays, source_frame=indices * 2)
    with pytest.raises(ValueError, match="unexpected arrays"):
        check_dataset(packed)
    indices[1] = 0
    np.savez_compressed(path, **arrays, frame_index=indices)
    with pytest.raises(ValueError, match="invalid frame_index"):
        check_dataset(packed)
