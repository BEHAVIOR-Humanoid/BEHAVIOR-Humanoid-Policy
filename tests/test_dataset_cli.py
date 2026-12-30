from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import EntryPoint
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FRAMES = 41
CAMERA = "observation.images.left"


class DatasetHelpTest(unittest.TestCase):
    def test_help_without_site_packages(self):
        result = subprocess.run(
            [sys.executable, "-S", "-B", "-m", "behavior_humanoid_policy.dataset", "--help"],
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, cwd=ROOT,
            text=True, capture_output=True, check=True,
        )
        self.assertIn("bhp-dataset", result.stdout)
        self.assertIn("--dry-run", result.stdout)


class DatasetCliTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "v3 with spaces"
        self.raw = self.root / "raw" / "episode_0000" / "data.npz"
        self.raw.parent.mkdir(parents=True)
        self.raw.touch()
        from v3_fixture import write_v3

        write_v3(self.source, episodes=[range(FRAMES)], img_size=224, action_shift=1)
        self.info = self.source / "meta/info.json"
        self.manifest = self.source / "conversion_manifest.json"
        scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
        self.main = EntryPoint("bhp-dataset", scripts["bhp-dataset"], "console_scripts").load()

    def cli(self, policy, *args, error=False):
        stdout, stderr = io.StringIO(), io.StringIO()
        command = ["--policy", policy, "--dataset", str(self.source), *map(str, args)]
        with redirect_stdout(stdout), redirect_stderr(stderr):
            if error:
                with self.assertRaises(SystemExit) as exc:
                    self.main(command)
                self.assertEqual(exc.exception.code, 2)
                self.assertNotIn("bhp-train ", stdout.getvalue())
                return stderr.getvalue().split("error: ", 1)[-1]
            self.main(command)
        return shlex.split(stdout.getvalue().splitlines()[-1])

    def snapshot(self):
        return {p: p.read_bytes() if p.is_file() else None for p in self.root.rglob("*")}

    def test_missing_wrist_is_refused_before_training_or_conversion(self):
        info = json.loads(self.info.read_text())
        del info["features"]["observation.images.wrist_left"]
        self.info.write_text(json.dumps(info))
        for policy in ("act", "diffusion", "pi05", "gr00t", "dreamzero", "psi0", "xr1"):
            with self.subTest(policy=policy):
                self.assertIn("wrist_left", self.cli(policy, "--dry-run", error=True))

    def test_direct_policies_reuse_the_input(self):
        self.raw.unlink()
        before = self.snapshot()
        for policy in ("act", "diffusion", "pi05"):
            with self.subTest(policy=policy):
                self.assertEqual(self.cli(policy),
                                 ["bhp-train", "--policy", policy, "--dataset", str(self.source), "--dry-run"])
                self.cli(policy, "--output-dir", self.root / "extra", error=True)
        self.assertEqual(before, self.snapshot())

    def test_preview_all_formats_without_writes(self):
        before = self.snapshot()
        target = self.root / "new dir" / "output"
        for policy in ("act", "diffusion", "pi05", "gr00t", "dreamzero", "psi0", "xr1"):
            with self.subTest(policy=policy):
                args = ["--policy", policy, "--dataset", str(self.source), "--dry-run"]
                derived = policy in ("gr00t", "dreamzero", "psi0", "xr1")
                if derived:
                    args.extend(["--output-dir", str(target)])
                result = subprocess.run(
                    [sys.executable, "-B", "-m", "behavior_humanoid_policy.dataset", *args],
                    env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, cwd=self.root,
                    text=True, capture_output=True, check=True,
                )
                self.assertIn("dry-run", result.stdout)
                if policy == "dreamzero":
                    self.assertIn("gr00t", result.stdout)
                path = target if derived else self.source
                self.assertEqual(shlex.split(result.stdout.splitlines()[-1]),
                                 ["bhp-train", "--policy", policy, "--dataset", str(path), "--dry-run"])
        self.assertEqual(before, self.snapshot())

    def test_recordings_cannot_be_used_as_a_v3_source(self):
        self.source = self.raw.parent.parent
        before = self.snapshot()
        for policy in ("act", "diffusion", "pi05", "gr00t", "dreamzero", "psi0", "xr1"):
            with self.subTest(policy=policy):
                args = () if policy in ("act", "diffusion", "pi05") else ("--output-dir", self.root / "derived")
                self.assertIn("meta/info.json", self.cli(policy, *args, error=True))
        self.assertEqual(before, self.snapshot())

    def test_refuse_incomplete_or_derived_input(self):
        original = json.loads(self.manifest.read_text())
        bad_length = dict(original, episodes=[dict(original["episodes"][0], frames_written=float(FRAMES))])
        for path, invalid in ((self.info, '{"codebase_version":"v2.1"}'), (self.manifest, '{"episodes":[]}'),
                              (self.manifest, json.dumps(dict(original, total_frames=FRAMES - 1))),
                              (self.manifest, json.dumps(bad_length)),
                              (self.manifest, json.dumps(dict(original, source_format="lerobot_v3.0"))),
                              (self.manifest, '{"episodes":[1]}'), (self.manifest, '{"episodes":{}}'),
                              (self.manifest, '[1]'), (self.manifest, '{'), (self.info, '{'), (self.info, None)):
            with self.subTest(path=path, invalid=invalid):
                saved = path.read_bytes()
                if invalid is None:
                    path.unlink()
                else:
                    path.write_text(invalid)
                self.assertIn(path.name, self.cli("act", "--dry-run", error=True))
                path.write_bytes(saved)
        self.cli("llm", error=True)

    def test_missing_or_invalid_fps_fails_before_conversion(self):
        info = json.loads(self.info.read_text())
        del info["fps"]
        for fps in (None, 0, -1, True, 1.5, "50"):
            with self.subTest(fps=fps):
                if fps is not None:
                    info["fps"] = fps
                self.info.write_text(json.dumps(info))
                args = ("--output-dir", self.root / "out")
                self.assertIn("fps", self.cli("gr00t", *args, "--dry-run", error=True))
                self.assertIn("fps", self.cli("gr00t", *args, error=True))
        self.assertFalse((self.root / "out").exists())

    def test_only_language_policies_require_current_prompts(self):
        manifest = json.loads(self.manifest.read_text())
        del manifest["language_version"]
        for record in (manifest, dict(manifest, language_version=2), dict(manifest, language_version=3)):
            self.manifest.write_text(json.dumps(record))
            for policy in ("act", "diffusion"):
                self.cli(policy, "--dry-run")
            for policy in ("pi05", "gr00t", "dreamzero", "psi0", "xr1"):
                with self.subTest(policy=policy, version=record.get("language_version")):
                    args = () if policy == "pi05" else ("--output-dir", self.root / "out")
                    self.assertIn("language", self.cli(policy, *args, "--dry-run", error=True))
        del manifest["language"]
        manifest["language_version"] = 4
        for mapping in (None, {}, ["pick"]):
            if mapping is not None:
                manifest["language"] = mapping
            self.manifest.write_text(json.dumps(manifest))
            self.assertIn("language", self.cli("pi05", error=True))
            self.cli("act")

    def test_reject_existing_and_overlapping_outputs(self):
        alias = self.root / "alias"
        alias.symlink_to(self.source)
        dangling = self.root / "dangling"
        dangling.symlink_to(self.root / "new")
        stale = self.root / "psi_val"
        stale.mkdir()
        (stale / "keep").write_text("unrelated")
        before = self.snapshot()
        for policy in ("gr00t", "dreamzero", "psi0", "xr1"):
            self.assertIn("--output-dir", self.cli(policy, error=True))
        targets = [self.source, self.source / "nested", self.source.parent, self.raw, stale,
                   alias / "new", dangling, self.raw / "child"]
        alternate_case = self.source.with_name(self.source.name.swapcase())
        if alternate_case.exists():
            targets.append(alternate_case / "nested")
        for target in targets:
            with self.subTest(target=target):
                self.assertIn("--output-dir", self.cli("psi0", "--output-dir", target, "--dry-run", error=True))
        # The default conversion has no split. An unrelated psi_val is left alone.
        self.cli("psi0", "--output-dir", self.root / "psi", "--dry-run")
        self.assertEqual(before, self.snapshot())

    def test_refuse_unsafe_camera_paths_and_incompatible_xr1_sizes(self):
        info = json.loads(self.info.read_text())
        info["features"][CAMERA]["shape"] = [128, 128, 3]
        self.info.write_text(json.dumps(info))
        args = ("--output-dir", self.root / "out", "--dry-run")
        self.assertIn("224", self.cli("xr1", *args, error=True))
        info["features"]["../../../outside"] = info["features"][CAMERA]
        self.info.write_text(json.dumps(info))
        self.assertIn("info.json", self.cli("gr00t", *args, error=True))

    def test_xr1_and_gr00t_can_preview_merged_tasks_without_a_manifest(self):
        from behavior_humanoid_policy.data.merge import merge
        from v3_fixture import write_v3

        other = write_v3(self.root / "mop", "mop_supermarket_floor", img_size=224, action_shift=1)
        merged = self.root / "merged"
        merge([self.source, other], merged)
        self.source = merged
        self.assertFalse((merged / "conversion_manifest.json").exists())
        before = self.snapshot()
        for policy in ("gr00t", "xr1"):
            self.cli(policy, "--dry-run", "--output-dir", self.root / "derived")
        self.assertEqual(before, self.snapshot())

    def test_xr1_rejects_corrupt_task_indices_before_writing(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        target = self.root / "derived"
        path = next(self.source.glob("data/*/*.parquet"))
        table = pq.read_table(path)
        for key in ("task_index", "episode_index"):
            for bad in (-1, 1, None):
                with self.subTest(key=key, bad=bad):
                    values = table[key].to_pylist()
                    values[-1] = bad
                    pq.write_table(table.set_column(table.column_names.index(key), key, pa.array(values)), path)
                    self.assertIn("indices", self.cli("xr1", "--output-dir", target, error=True))
                    self.assertFalse(target.exists())

    def test_xr1_rejects_inconsistent_manifest_before_writing(self):
        target = self.root / "derived"
        manifest = json.loads(self.manifest.read_text())
        original = manifest["episodes"][0]
        for change in ({"task_index": 1}, {"task_index": False}, {"task_index": 0.0},
                       {"activity": "mop_supermarket_floor"}):
            with self.subTest(change=change):
                manifest["episodes"] = [{**original, **change}]
                self.manifest.write_text(json.dumps(manifest))
                for args in (("--dry-run",), ()):
                    self.assertIn("task table", self.cli("xr1", "--output-dir", target, *args, error=True))
                self.assertFalse(target.exists())

    def test_real_converted_trees_pass_their_trainers_dataset_checks(self):
        from behavior_humanoid_policy.policy.dreamzero import train_adapter as dreamzero
        from behavior_humanoid_policy.policy.gr00t import train_adapter as gr00t
        from behavior_humanoid_policy.policy.psi0 import train_adapter as psi0
        from behavior_humanoid_policy.policy.xr1 import train_adapter as xr1

        self.raw.unlink()
        before = self.snapshot()
        for policy in ("gr00t", "dreamzero", "psi0", "xr1"):
            with self.subTest(policy=policy):
                output = self.root / "derived" / policy
                self.assertEqual(self.cli(policy, "--output-dir", output),
                                 ["bhp-train", "--policy", policy, "--dataset", str(output), "--dry-run"])
                result = json.loads((output / "conversion_manifest.json").read_text())
                self.assertEqual((result["input"], result["total_frames"]), (str(self.source), FRAMES))
        gr00t.check_dataset(self.root / "derived/gr00t")
        dreamzero.check_dataset(self.root / "derived/dreamzero")
        psi0.check_dataset(self.root / "derived/psi0", action_dim=80, odim=48)
        self.assertFalse((self.root / "derived/psi0_val").exists())
        xr1.check_dataset(self.root / "derived/xr1")
        self.assertEqual(before, {p: v for p, v in self.snapshot().items()
                                  if not p.is_relative_to(self.root / "derived")})
