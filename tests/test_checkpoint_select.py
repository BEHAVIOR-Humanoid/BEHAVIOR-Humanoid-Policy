from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from behavior_humanoid_policy.checkpoint import selection as cs  # noqa: E402


def _write(path: Path, text: str = "{}") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def C(step: int, run: str = "r") -> cs.Checkpoint:
    return cs.Checkpoint(step, f"/{run}/{step}", run)


class CheckpointSelectionTest(unittest.TestCase):
    def select(self, steps, run: str = "r") -> list[int]:
        return [c.step for c in cs.select_rollout_checkpoints([C(s, run) for s in steps])]

    def test_the_second_is_the_one_closest_to_half_the_last(self) -> None:
        # ACT: every 10k and a last at 46k (100.7 epochs); half is 23k (50.4 epochs),
        # so 20k (43.8 epochs), not the second-last 40k or the middle of the list, 30k.
        self.assertEqual(self.select((10_000, 20_000, 30_000, 40_000, 46_000)), [46_000, 20_000])
        # GR00T: every 4k and a last at 19k; half is 9.5k, so 8k.
        self.assertEqual(self.select((4_000, 8_000, 12_000, 16_000, 19_000)), [19_000, 8_000])
        # A checkpoint at exactly half the last (multi-task ACT, every 40k up to 480k).
        self.assertEqual(self.select(range(40_000, 480_001, 40_000)), [480_000, 240_000])

    def test_it_is_the_same_for_every_policy_and_needs_no_epochs(self) -> None:
        for policy in ("act", "diffusion", "pi05", "gr00t", "psi0", "xr1"):
            chain = [cs.Checkpoint(s, f"/{policy}/{s}", policy) for s in (1_000, 2_000, 3_000, 4_000)]
            self.assertEqual([c.step for c in cs.select_rollout_checkpoints(chain)], [4_000, 2_000], policy)

    def test_a_tie_goes_to_the_earlier(self) -> None:
        # Half of 100 is 50: 40 and 60 are equally close.
        self.assertEqual(self.select((20, 40, 60, 80, 100)), [100, 40])

    def test_order_and_repeated_steps_do_not_matter(self) -> None:
        self.assertEqual(self.select((100, 70, 40, 70)), [100, 40])

    def test_a_lone_checkpoint_is_the_only_one(self) -> None:
        self.assertEqual(self.select((5,)), [5])
        self.assertEqual(self.select(()), [])
        self.assertEqual(self.select((1, 2)), [2, 1])


def make_lerobot_checkpoint(run: Path, step: int, complete: bool = True) -> Path:
    path = run / "train" / "checkpoints" / f"{step:06d}"
    for name in cs.LEROBOT_REQUIRED + ("train_config.json", "policy_preprocessor_step_3_normalizer_processor.safetensors"):
        _write(path / "pretrained_model" / name)
    if complete:
        _write(path / "training_state" / "training_step.json", json.dumps({"step": step}))
        _write(path / "training_state" / "optimizer_state.safetensors", "x")
        _write(path / "training_state" / "optimizer_param_groups.json", "[]")
    return path


def make_gr00t_checkpoint(run: Path, step: int, name: str = "job") -> Path:
    path = run / "train" / name / f"checkpoint-{step}"
    for file in ("config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                 "model.safetensors.index.json", "processor_config.json", "statistics.json", "embodiment_id.json",
                 "trainer_state.json", "training_args.bin", "scheduler.pt", "rng_state_0.pth", "zero_to_fp32.py",
                 "latest", "experiment_cfg/conf.yaml"):
        _write(path / file)
    _write(path / f"global_step{step}" / "bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt", "x")
    return path


def make_psi0_checkpoint(run: Path, step: int) -> Path:
    psi_run = run / "train" / "finetune" / "job.sonic"
    for file in ("argv.txt", "run_config.json", "dataset_statistics.json", "envs.txt"):
        _write(psi_run / file)
    path = psi_run / "checkpoints" / f"ckpt_{step}"
    for file in ("model.safetensors", "optimizer.bin", "scheduler.bin", "random_states_0.pkl"):
        _write(path / file)
    return path


def make_xr1_checkpoint(run: Path, step: int) -> Path:
    path = run / "train" / f"checkpoint-{step}"
    for file in cs.XR1_REQUIRED + ("processor/vocab.json", "trainer.ckpt/latest", "trainer.ckpt/checkpoint/x.pt"):
        _write(path / file)
    return path


class TmpDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)


class CheckpointLayoutTest(TmpDirTestCase):

    def test_step_names_must_match_the_policy(self) -> None:
        for policy, directory in (("act", "000042"), ("diffusion", "000042"), ("pi05", "000042"),
                                  ("gr00t", "checkpoint-42"), ("psi0", "ckpt_42"), ("xr1", "checkpoint-42")):
            with self.subTest(policy=policy):
                self.assertEqual(cs.checkpoint_step(policy, Path(directory)), 42)
                for invalid in {"000042", "checkpoint-42", "ckpt_42", "pretrained_model", "last",
                                "checkpoint-", "ckpt_", directory + ".tmp", directory + "²"} - {directory}:
                    self.assertIsNone(cs.checkpoint_step(policy, Path(invalid)))
        for name in ("dreamzero", "llm", "unknown"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                cs.list_checkpoints(name, self.tmp)

    def test_only_complete_checkpoints_count(self) -> None:
        run = self.tmp / "act_run"
        make_lerobot_checkpoint(run, 1000)
        make_lerobot_checkpoint(run, 2000, complete=False)   # killed while saving
        (run / "train" / "checkpoints" / "last").symlink_to(run / "train" / "checkpoints" / "001000")
        self.assertEqual([c.step for c in cs.list_checkpoints("act", run)], [1000])
        gr00t = self.tmp / "gr00t_run"
        make_gr00t_checkpoint(gr00t, 500)
        broken = make_gr00t_checkpoint(gr00t, 900)
        (broken / "trainer_state.json").unlink()
        self.assertEqual([c.step for c in cs.list_checkpoints("gr00t", gr00t)], [500])
        psi0 = self.tmp / "psi0_run"
        make_psi0_checkpoint(psi0, 40)
        self.assertEqual([c.step for c in cs.list_checkpoints("psi0", psi0)], [40])
        xr1 = self.tmp / "xr1_run"
        make_xr1_checkpoint(xr1, 7)
        self.assertEqual([c.step for c in cs.list_checkpoints("xr1", xr1)], [7])

    def test_single_gpu_gr00t_resume_and_selection_require_hf_state(self) -> None:
        ckpt = self.tmp / "train" / "job" / "checkpoint-1"
        for name in ("config.json", "model.safetensors", *cs.gr00t.PROCESSOR_FILES, "trainer_state.json",
                     "optimizer.pt", "scheduler.pt", "rng_state.pth"):
            _write(ckpt / name)
        self.assertEqual([c.step for c in cs.list_checkpoints("gr00t", self.tmp)], [1])
        stage = cs.gr00t.TrainingConfig.prepare_resume
        out = self.tmp / "new"
        stage(ckpt, out, "job", ["--num-gpus", "1"])
        self.assertTrue((ckpt / "optimizer.pt").samefile(out / "job" / ckpt.name / "optimizer.pt"))
        with self.assertRaisesRegex(ValueError, "saved by 1"):
            stage(ckpt, out, "other", ["--num-gpus", "2"])
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"):
            with self.subTest(missing=name):
                (ckpt / name).unlink()
                self.assertFalse(cs.is_complete("gr00t", ckpt))
                with self.assertRaises(ValueError):
                    stage(ckpt, out, "other", ["--num-gpus", "1"])
                _write(ckpt / name)

    def test_a_resumed_chain_counts_every_run_once_per_step(self) -> None:
        first, second = self.tmp / "a", self.tmp / "b"
        make_gr00t_checkpoint(first, 100)
        make_gr00t_checkpoint(first, 200)
        make_gr00t_checkpoint(second, 200)   # hard-linked in by the resume
        make_gr00t_checkpoint(second, 300)
        chain = cs.chain_checkpoints("gr00t", [first, second])
        self.assertEqual([(c.step, Path(c.run_dir).name) for c in chain], [(100, "a"), (200, "b"), (300, "b")])
        chosen = cs.select_rollout_checkpoints(chain)
        # Half of 300 is 150: 100 and 200 are equally close, and the earlier wins.
        self.assertEqual([(c.step, Path(c.run_dir).name) for c in chosen], [(300, "b"), (100, "a")])


class InferenceFilesTest(TmpDirTestCase):
    def rels(self, policy: str, path: Path, run: Path) -> set[str]:
        return {rel for _, rel in cs.inference_files(policy, path, run_dir=run)}

    def test_lerobot_ships_the_pretrained_model(self) -> None:
        run = self.tmp / "pi05"
        path = make_lerobot_checkpoint(run, 1000)
        rels = self.rels("pi05", path, run)
        self.assertIn("pretrained_model/model.safetensors", rels)
        self.assertIn("pretrained_model/policy_preprocessor_step_3_normalizer_processor.safetensors", rels)
        self.assertTrue(all(r.startswith("pretrained_model/") for r in rels))

    def test_sibling_pi05_outputs_keep_distinct_initialization(self) -> None:
        from behavior_humanoid_policy.policy.pi05 import train_adapter as pi05

        run = self.tmp / "run"
        for name, init in (("train", "new_expert"), ("another", "pretrained")):
            config = pi05.TrainingConfig(action_init=init, pretrained_path="/no/such/base")
            pi05.write_init_snapshot(config, run / name)
            self.assertFalse((run / name).exists())
        self.assertEqual(cs.trained_init([run])["action_init"], "new_expert")
        self.assertEqual(json.loads(pi05.init_path(run / "another").read_text())["action_init"], "pretrained")

    def test_old_language_files_are_not_exported(self) -> None:
        for policy, make in (("xr1", make_xr1_checkpoint), ("gr00t", make_gr00t_checkpoint),
                             ("psi0", make_psi0_checkpoint), ("pi05", make_lerobot_checkpoint)):
            with self.subTest(policy=policy):
                run = self.tmp / policy
                path = make(run, 100)
                for folder in (run / "train", path, path.parent.parent):
                    _write(folder / "training_stage_language.json", "not JSON")
                if policy == "pi05":
                    _write(path / "pretrained_model/training_stage_language.json")
                self.assertFalse(any(Path(rel).name == "training_stage_language.json"
                                     for rel in self.rels(policy, path, run)))

    def test_export_checks_the_resolved_run_boundary_for_fps(self) -> None:
        for policy, make in (("gr00t", make_gr00t_checkpoint), ("psi0", make_psi0_checkpoint)):
            with self.subTest(policy=policy):
                run = self.tmp / policy
                checkpoint = make(run, 10)
                alias = self.tmp / f"{policy}-alias"
                alias.symlink_to(run, target_is_directory=True)
                rate = run / "train/dataset_fps.json"
                _write(rate, '{"fps": 25}')
                self.assertIn(rate.name, self.rels(policy, checkpoint, alias))
                self.assertIn(rate.name, self.rels(policy, alias / checkpoint.relative_to(run), run))

    def test_export_excludes_fps_symlinked_outside_the_run(self) -> None:
        outside = self.tmp / "dataset_fps.json"
        _write(outside, '{"fps": 25}')
        for policy, make in (("gr00t", make_gr00t_checkpoint), ("psi0", make_psi0_checkpoint)):
            with self.subTest(policy=policy):
                run = self.tmp / policy
                checkpoint = make(run, 10)
                model = checkpoint if policy == "gr00t" else checkpoint.parent.parent
                (model / outside.name).symlink_to(outside)
                self.assertNotIn(outside.name, self.rels(policy, checkpoint, run))

    def test_gr00t_drops_optimizer_and_trainer_state(self) -> None:
        run = self.tmp / "gr00t"
        rels = self.rels("gr00t", make_gr00t_checkpoint(run, 10), run)
        self.assertEqual(rels, {"config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                                "model.safetensors.index.json", "processor_config.json", "statistics.json",
                                "embodiment_id.json", "experiment_cfg/conf.yaml"})

    def test_psi0_ships_a_run_directory_with_one_step(self) -> None:
        run = self.tmp / "psi0"
        rels = self.rels("psi0", make_psi0_checkpoint(run, 40), run)
        self.assertEqual(rels, {"argv.txt", "run_config.json", "dataset_statistics.json", "envs.txt",
                                "checkpoints/ckpt_40/model.safetensors"})

    def test_xr1_drops_trainer_ckpt(self) -> None:
        run = self.tmp / "xr1"
        rels = self.rels("xr1", make_xr1_checkpoint(run, 7), run)
        self.assertEqual(rels, set(cs.XR1_REQUIRED) | {"processor/vocab.json"})

    def test_rollout_does_not_require_resume_state(self) -> None:
        for policy, make, state in (
            ("act", make_lerobot_checkpoint, "training_state"),
            ("gr00t", make_gr00t_checkpoint, "trainer_state.json"),
            ("psi0", make_psi0_checkpoint, "optimizer.bin"),
            ("xr1", make_xr1_checkpoint, "trainer.ckpt"),
        ):
            with self.subTest(policy=policy):
                run = self.tmp / policy
                path = make(run, 42)
                before = self.rels(policy, path, run)
                self.assertTrue(cs.is_complete(policy, path))
                (path / state).rename(run / "removed")
                self.assertFalse(cs.is_complete(policy, path))
                self.assertEqual(self.rels(policy, path, run), before)

    def test_gr00t_processor_directory_and_top_level_precedence(self) -> None:
        run = self.tmp / "gr00t"
        path = make_gr00t_checkpoint(run, 10)
        (path / "processor").mkdir()
        for name in ("processor_config.json", "statistics.json", "embodiment_id.json"):
            (path / name).rename(path / "processor" / name)
        self.assertTrue(cs.is_complete("gr00t", path))
        self.assertIn("processor/statistics.json", self.rels("gr00t", path, run))
        _write(path / "processor_config.json")
        self.assertFalse(cs.is_complete("gr00t", path))
        with self.assertRaises(cs.MissingInferenceFile):
            self.rels("gr00t", path, run)

    def test_a_missing_inference_file_is_an_error(self) -> None:
        run = self.tmp / "x"
        path = make_xr1_checkpoint(run, 7)
        (path / "stats.json").unlink()
        with self.assertRaisesRegex(cs.MissingInferenceFile, "stats.json"):
            cs.inference_files("xr1", path)

    def test_pushed_checkpoints_pass_the_rollout_launcher_checks(self) -> None:
        """Export each policy's inference files and ask bhp-infer to load the layout."""
        makers = {"act": make_lerobot_checkpoint, "gr00t": make_gr00t_checkpoint,
                  "psi0": make_psi0_checkpoint, "xr1": make_xr1_checkpoint}
        for policy, make in makers.items():
            with self.subTest(policy=policy):
                run = self.tmp / f"src_{policy}"
                staged = self.tmp / f"staged_{policy}" / "checkpoints" / "10"
                checkpoint = make(run, 10)
                if policy == "xr1":
                    _write(checkpoint / "xr1_checkpoint.json", json.dumps({
                        "format": "bhp-xr1-v1", "state_shape": [48], "action_shape": [30, 80]}))
                for source, rel in cs.inference_files(policy, checkpoint, run_dir=run):
                    _write(staged / rel, source.read_text())
                check = {
                    "act": "for f in config.json model.safetensors policy_preprocessor.json policy_postprocessor.json; "
                           "do test -f \"$C/pretrained_model/$f\" || exit 1; done",
                    "gr00t": "test -f \"$C/config.json\" && test -f \"$C/processor_config.json\" && "
                             "test -f \"$C/statistics.json\" && test -f \"$C/embodiment_id.json\" && "
                             "compgen -G \"$C/model*.safetensors\" >/dev/null",
                    "psi0": "test -f \"$C/argv.txt\" && test -f \"$C/run_config.json\" && "
                            "compgen -G \"$C/checkpoints/ckpt_*\" >/dev/null",
                    "xr1": "for f in xr1_checkpoint.json model_states.pt run_config.json stats.json "
                           "processor/config.json processor/tokenizer.json; do test -f \"$C/$f\" || exit 1; done",
                }[policy]
                result = subprocess.run(["bash", "-c", check], env={"C": str(staged), "PATH": os.environ["PATH"]})
                self.assertEqual(result.returncode, 0, f"{policy}: staged checkpoint fails the rollout checks")
                from shell_harness import ClusterHarness
                root = self.tmp / f"repo_{policy}"
                root.mkdir()
                h = ClusterHarness(root)
                env = h.env(BH_REPO_ROOT=str(h.bh_repo), EVAL_PYTHON=str(h.bin / "python"),
                            ISAAC_PYTHON=sys.executable, XR1_SERVER_DEVICE="cuda:1",
                            XR1_PYTHON=str(h.bin / "python"),
                            PYTHONPATH=str(h.repo / "src"))
                cmd = [sys.executable, "-m", "behavior_humanoid_policy.infer", "--policy", policy,
                       "--checkpoint", str(staged), "--activity", "make_coffee", "--out", str(root / "out"),
                       "--dry-run"]
                result = subprocess.run(cmd, env=env, cwd=root, capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("COMMAND=", result.stdout)
                self.assertFalse((root / "out").exists())


class CheckpointCliTest(TmpDirTestCase):
    def test_cli_follows_a_resume_and_uses_the_recorded_batch(self) -> None:
        dataset = self.tmp / "dataset"
        _write(dataset / "meta" / "info.json", json.dumps({"total_frames": 51}))
        source, resumed = self.tmp / "x__act__1", self.tmp / "x__act__2"
        for step in (20, 40, 60):
            make_lerobot_checkpoint(source, step)
        for step in (80, 100):
            path = make_lerobot_checkpoint(resumed, step)
            _write(path / "pretrained_model" / "train_config.json", json.dumps({"batch_size": 25}))
        _write(resumed / "train.log", f"accelerate launch --num_processes 2 x --resume_from "
                                      f"{source}/train/checkpoints/000060\n")
        _write(resumed / "train" / "status.json", json.dumps({"exit_code": 0, "dataset_dir": str(dataset)}))
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            self.assertEqual(cs.main([str(resumed), "--json"]), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(result["policy"], "act")   # from the directory name
        self.assertEqual(result["effective_batch"], 50)   # 25 per process x 2 processes
        self.assertEqual(result["runs"], [str(source), str(resumed)])
        # step x 50 / 51 frames: 100 -> 98.0 epochs; half is 49.0, and 40 (39.2) and 60 (58.8) are
        # equally close, so the earlier.
        self.assertEqual([(r["role"], r["step"], r["epochs"]) for r in result["rollout"]],
                         [("second", 40, 39.22), ("last", 100, 98.04)])
        self.assertEqual(len(result["checkpoints"]), 5)

    def test_old_request_recovers_the_full_run_chain(self) -> None:
        first, second = self.tmp / "first", self.tmp / "second"
        _write(second / "pipeline_request.json", json.dumps({"chain": [str(first)]}))
        self.assertEqual(cs.run_chain(second), [first, second])


class LerobotCompletenessTest(unittest.TestCase):
    def test_a_save_cut_off_in_the_optimizer_state_is_incomplete(self) -> None:
        from behavior_humanoid_policy.checkpoint.selection import is_complete

        with tempfile.TemporaryDirectory() as tmp:
            path = make_lerobot_checkpoint(Path(tmp), 2000)
            self.assertTrue(is_complete("pi05", path))
            (path / "training_state" / "optimizer_param_groups.json").unlink()
            self.assertFalse(is_complete("pi05", path))


if __name__ == "__main__":
    unittest.main()
