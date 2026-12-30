"""pi0.5's action_init variants: the bake that derives them, and how a run selects one.

The derivation runs on small synthetic safetensors files whose tensor names come from the
real LeRobot modules at tiny sizes, never on the 14.5 GB base.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.checkpoint import selection as checkpoint_select  # noqa: E402
from behavior_humanoid_policy.policy.pi05 import train_adapter as pi05  # noqa: E402
from behavior_humanoid_policy.policy._shared import policy_cli_args  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WIDTH, ACTION_DIM, VOCAB = 32, 80, 64
HAVE_LEROBOT = all(importlib.util.find_spec(name) is not None
                   for name in ("torch", "safetensors", "transformers", "lerobot"))


def load_prepare():
    return importlib.import_module("behavior_humanoid_policy.policy.pi05.prepare_base")


def tiny_expert_config():
    from lerobot.policies.pi05.modeling_pi05 import GemmaConfig

    return GemmaConfig(width=WIDTH, depth=2, mlp_dim=64, num_heads=2, num_kv_heads=1, head_dim=16)


def tiny_expert_state(prepare) -> dict:
    """The action expert's tensors, by name, as LeRobot's full PiGemmaForCausalLM has them."""
    import torch
    from lerobot.policies.pi_gemma import PiGemmaForCausalLM

    config = prepare.expert_hf_config({"x.gemma_expert.model.layers.0.a": None,
                                       "x.gemma_expert.model.layers.1.a": None},
                                      "x.gemma_expert.", tiny_expert_config())
    config.vocab_size = VOCAB
    torch.manual_seed(123)
    expert = PiGemmaForCausalLM(config=config)
    expert.model.embed_tokens = None  # as PaliGemmaWithExpertModel does
    return {name: tensor.detach().clone() for name, tensor in expert.state_dict().items()}


def write_source(root: Path, prepare) -> tuple[Path, dict]:
    """A tiny ``pretrained`` bake: widened projections with zero padding, an expert, a VLM."""
    import torch
    from safetensors.torch import save_file

    torch.manual_seed(7)
    tensors = {
        "action_in_proj.weight": torch.randn(WIDTH, ACTION_DIM),
        "action_in_proj.bias": torch.randn(WIDTH),
        "action_out_proj.weight": torch.randn(ACTION_DIM, WIDTH),
        "action_out_proj.bias": torch.randn(ACTION_DIM),
        "time_mlp_in.weight": torch.randn(WIDTH, WIDTH),
        "time_mlp_in.bias": torch.randn(WIDTH),
        "time_mlp_out.weight": torch.randn(WIDTH, WIDTH),
        "time_mlp_out.bias": torch.randn(WIDTH),
        "paligemma_with_expert.paligemma.lm_head.weight": torch.randn(VOCAB, WIDTH),
        "paligemma_with_expert.paligemma.model.language_model.layers.0.mlp.up_proj.weight": torch.randn(64, WIDTH),
        "paligemma_with_expert.paligemma.model.vision_tower.embeddings.patch_embedding.weight": torch.randn(8, 3, 2, 2),
    }
    tensors["action_in_proj.weight"][:, 32:] = 0
    tensors["action_out_proj.weight"][32:] = 0
    tensors["action_out_proj.bias"][32:] = 0
    for name, tensor in tiny_expert_state(prepare).items():
        tensors["paligemma_with_expert.gemma_expert." + name] = torch.randn_like(tensor)
    root.mkdir(parents=True)
    save_file(tensors, str(root / "model.safetensors"), metadata={"format": "pt"})
    (root / "config.json").write_text(json.dumps({"type": "pi05", "max_action_dim": 80}))
    (root / "policy_preprocessor.json").write_text(json.dumps(
        {"steps": [{"registry_name": "tokenizer_processor", "config": {"max_length": 300}}]}))
    (root / "policy_postprocessor.json").write_text(json.dumps({"steps": []}))
    provenance = {"source_repo": "lerobot/pi05_base", "revision": "22c30e5", "baked_at": "2026-10-19T02:04:05+00:00",
                  "max_action_dim": 80, "max_state_dim": 48, "tokenizer_max_length": 300,
                  "source_action_dim": 32, "measured_prompt_tokens": {"x/max_bin": 232}}
    (root / pi05.PROVENANCE_FILENAME).write_text(json.dumps(provenance))  # a legacy bake: no action_init
    return root, tensors


def tensor_bytes(path: Path) -> tuple[bytes, dict[str, bytes]]:
    """The header bytes and each tensor's raw bytes."""
    data = path.read_bytes()
    size = int.from_bytes(data[:8], "little")
    header = json.loads(data[8:8 + size])
    header.pop("__metadata__", None)
    start = 8 + size
    return data[:start], {key: data[start + entry["data_offsets"][0]:start + entry["data_offsets"][1]]
                          for key, entry in header.items()}


@unittest.skipUnless(HAVE_LEROBOT, "needs torch, safetensors, transformers and lerobot")
class DeriveVariantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.prepare = load_prepare()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.source, cls.source_tensors = write_source(cls.tmp / "pi05_base_a80", cls.prepare)
        cls.out = {}
        cls.provenance = {}
        for action_init in ("new_projections", "new_expert"):
            cls.out[action_init] = cls.tmp / action_init
            cls.provenance[action_init] = cls.derive(action_init, cls.out[action_init])

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @classmethod
    def derive(cls, action_init: str, out: Path, seed: int = 0) -> dict:
        with patch("sys.stdout"):
            return cls.prepare.derive_variant(cls.source, out, action_init, seed, expert_config=tiny_expert_config())

    def expected_keys(self, action_init: str) -> set[str]:
        keys = {"action_in_proj.weight", "action_in_proj.bias", "action_out_proj.weight", "action_out_proj.bias"}
        if action_init == "new_expert":
            keys |= {key for key in self.source_tensors
                     if key.startswith("time_mlp_") or ".gemma_expert." in key}
        return keys

    def test_each_variant_replaces_exactly_its_tensors(self) -> None:
        source_header, source = tensor_bytes(self.source / "model.safetensors")
        for action_init, out in self.out.items():
            with self.subTest(action_init):
                header, derived = tensor_bytes(out / "model.safetensors")
                # Same header: every name, dtype, shape and offset, and the metadata.
                self.assertEqual(header, source_header)
                self.assertEqual((out / "model.safetensors").stat().st_size,
                                 (self.source / "model.safetensors").stat().st_size)
                changed = {key for key in source if derived[key] != source[key]}
                self.assertEqual(changed, self.expected_keys(action_init))
                self.assertEqual(sorted(self.provenance[action_init]["reinitialized_tensors"]),
                                 sorted(self.expected_keys(action_init)))
                for name in self.prepare.COPIED_FILES:
                    self.assertEqual((out / name).read_bytes(), (self.source / name).read_bytes())
                self.assertFalse((out / "model.safetensors.partial").exists())

    def test_shapes_and_dtypes_load_back(self) -> None:
        from safetensors.torch import load_file

        for action_init, out in self.out.items():
            loaded = load_file(str(out / "model.safetensors"))
            for key, tensor in self.source_tensors.items():
                self.assertEqual(loaded[key].shape, tensor.shape, key)
                self.assertEqual(loaded[key].dtype, tensor.dtype, key)

    def test_fresh_values_follow_lerobots_init(self) -> None:
        import torch
        from safetensors.torch import load_file

        fresh = load_file(str(self.out["new_expert"] / "model.safetensors"))
        header, _, _ = self.prepare.read_header(self.out["new_expert"] / "model.safetensors")
        # The padding the pretrained bake zeroes is now drawn like the rest of the tensor.
        self.assertTrue(torch.count_nonzero(fresh["action_in_proj.weight"][:, 32:]))
        self.assertTrue(torch.count_nonzero(fresh["action_out_proj.bias"][32:]))
        for key in self.expected_keys("new_expert"):
            want = self.prepare.expected_std(key, header[key]["shape"], header)
            values = fresh[key].float()
            if want == 0.0:
                self.assertEqual(int(torch.count_nonzero(values)), 0, key)
                continue
            self.assertTrue(torch.count_nonzero(values), key)
            self.assertAlmostEqual(values.std().item() / want, 1.0, delta=max(0.25, 4 / (2 * values.numel()) ** 0.5),
                                   msg=key)
            if not key.endswith("lm_head.weight"):  # nn.Linear default: U(-b, b), b = sqrt(3) * std
                self.assertLessEqual(values.abs().max().item(), want * 3 ** 0.5 * (1 + 1e-6), key)

        # Against a full PiGemmaForCausalLM built by LeRobot: same zero tensors, same scale.
        full = tiny_expert_state(self.prepare)
        for name, tensor in full.items():
            key = "paligemma_with_expert.gemma_expert." + name
            ours, theirs = fresh[key].float(), tensor.float()
            self.assertEqual(bool(torch.count_nonzero(ours)), bool(torch.count_nonzero(theirs)), key)
            if torch.count_nonzero(theirs) and theirs.numel() > 100:
                self.assertAlmostEqual(ours.std().item() / theirs.std().item(), 1.0, delta=0.2, msg=key)

    def test_fresh_values_are_deterministic_per_seed(self) -> None:
        again = self.tmp / "again"
        self.derive("new_expert", again, seed=0)
        self.assertEqual((again / "model.safetensors").read_bytes(),
                         (self.out["new_expert"] / "model.safetensors").read_bytes())
        other = self.tmp / "other_seed"
        self.derive("new_projections", other, seed=1)
        _, a = tensor_bytes(other / "model.safetensors")
        _, b = tensor_bytes(self.out["new_projections"] / "model.safetensors")
        self.assertNotEqual(a["action_in_proj.weight"], b["action_in_proj.weight"])
        # One seeded stream, projections first: both variants draw the same projections.
        _, expert = tensor_bytes(self.out["new_expert"] / "model.safetensors")
        for key in ("action_in_proj.weight", "action_in_proj.bias", "action_out_proj.weight", "action_out_proj.bias"):
            self.assertEqual(expert[key], b[key], key)

    def test_provenance(self) -> None:
        source_header_sha = self.prepare.header_sha256(self.source / "model.safetensors")
        for action_init, out in self.out.items():
            with self.subTest(action_init):
                provenance = json.loads((out / pi05.PROVENANCE_FILENAME).read_text())
                self.assertEqual(provenance, self.provenance[action_init])
                self.assertEqual(provenance["action_init"], action_init)
                self.assertEqual(pi05.baked_action_init(provenance), action_init)
                self.assertEqual(provenance["init_seed"], 0)
                self.assertEqual(provenance["derived_from"]["path"], str(self.source.resolve()))
                self.assertEqual(provenance["derived_from"]["action_init"], "pretrained")
                self.assertEqual(provenance["derived_from"]["header_sha256"], source_header_sha)
                self.assertEqual(provenance["derived_from"]["baked_at"], "2026-10-19T02:04:05+00:00")
                # What the source measured still holds: same tokenizer, dims and revision.
                for key in ("revision", "max_action_dim", "tokenizer_max_length", "measured_prompt_tokens"):
                    self.assertEqual(provenance[key], json.loads((self.source / pi05.PROVENANCE_FILENAME).read_text())[key])
                self.assertIn("projections", provenance["init_rules"])
                self.assertEqual("expert_layers" in provenance["init_rules"], action_init == "new_expert")

    def test_verify_accepts_its_variant_and_refuses_another(self) -> None:
        config = pi05.TrainingConfig()
        for action_init, out in self.out.items():
            with patch("sys.stdout"):
                self.prepare.verify(out, config, action_init, self.source)
            with self.assertRaisesRegex(SystemExit, "baked for action_init"), patch("sys.stdout"):
                self.prepare.verify(out, config, "pretrained", self.source)
        with patch("sys.stdout"):
            self.prepare.verify(self.source, config, "pretrained")

    def test_refuses_a_non_pretrained_source_or_writing_over_it(self) -> None:
        with self.assertRaisesRegex(ValueError, "derive from the pretrained bake"), patch("sys.stdout"):
            self.prepare.derive_variant(self.out["new_projections"], self.tmp / "x", "new_expert")
        with self.assertRaisesRegex(ValueError, "its own directory"):
            self.prepare.derive_variant(self.source, self.source, "new_projections")

    def test_main_derives_reports_and_bakes_the_source_first_when_missing(self) -> None:
        out = self.tmp / "main_newproj"
        with patch("sys.stdout"):
            self.prepare.main(["--action-init", "new_projections", "--source-dir", str(self.source),
                               "--out-dir", str(out)])
        self.assertEqual(json.loads((out / pi05.PROVENANCE_FILENAME).read_text())["action_init"], "new_projections")
        with self.assertRaisesRegex(SystemExit, "holds the action_init=new_projections bake"):
            self.prepare.main(["--action-init", "new_expert", "--source-dir", str(self.source), "--out-dir", str(out)])

        missing = self.tmp / "fresh_machine" / "pi05_base_a80"
        baked = []

        def bake(directory, _config, _args):
            baked.append(directory)
            write_source(directory, self.prepare)

        with patch.object(self.prepare, "bake_pretrained", side_effect=bake), patch("sys.stdout"):
            self.prepare.main(["--source-dir", str(missing), "--out-dir", str(self.tmp / "fresh_machine" / "newproj")])
        self.assertEqual(baked, [missing.resolve()])
        self.assertTrue((self.tmp / "fresh_machine" / "newproj" / pi05.PROVENANCE_FILENAME).is_file())


class RecipeSelectionTest(unittest.TestCase):
    def test_setup_preserves_nonempty_source_and_variant_without_provenance(self):
        prepare = load_prepare()
        for name in ("pretrained", "new_projections"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                with patch.object(pi05, "CHECKPOINTS_DIR", Path(tmp)):
                    directory = pi05.base_dir_for(name)
                    directory.mkdir()
                    sentinel = directory / "model.safetensors"
                    sentinel.write_bytes(b"existing")
                    with self.assertRaisesRegex(SystemExit, "provenance.json"):
                        prepare.main(["--no-clobber"])
                    self.assertEqual(sentinel.read_bytes(), b"existing")

    def test_action_init_resolves_the_base(self) -> None:
        checkpoints = REPO / "checkpoints"
        self.assertEqual(pi05.TrainingConfig().action_init, "new_projections")
        self.assertEqual(pi05.TrainingConfig().pretrained_path, str(checkpoints / "pi05_base_a80_newproj"))
        self.assertEqual(pi05.TrainingConfig(action_init="new_expert").pretrained_path,
                         str(checkpoints / "pi05_base_a80_newexpert"))
        self.assertEqual(pi05.TrainingConfig(action_init="pretrained").pretrained_path,
                         str(checkpoints / "pi05_base_a80"))
        # An explicit path is used as given; None still means LeRobot's fresh weights.
        self.assertEqual(pi05.TrainingConfig(action_init="new_expert", pretrained_path="/x").pretrained_path, "/x")
        self.assertIsNone(pi05.TrainingConfig(pretrained_path=None).pretrained_path)
        with self.assertRaisesRegex(ValueError, "action_init must be one of"):
            pi05.TrainingConfig(action_init="bogus").validate()

    def test_launcher_flag_sets_action_init_and_never_reaches_lerobot(self) -> None:
        config, rest = pi05.TrainingConfig().with_launcher_args(["--steps", "10", "--action_init", "new_expert"])
        self.assertEqual(config.action_init, "new_expert")
        self.assertTrue(config.pretrained_path.endswith("pi05_base_a80_newexpert"))
        self.assertEqual(rest, ["--steps", "10"])
        # Last one wins, = form too; an explicit path stays.
        config, _ = pi05.TrainingConfig(pretrained_path="/x").with_launcher_args(
            ["--action_init=pretrained", "--action_init", "new_expert"])
        self.assertEqual((config.action_init, config.pretrained_path), ("new_expert", "/x"))
        # "auto" on the command line is resolved for LeRobot.
        _, rest = pi05.TrainingConfig().with_launcher_args(["--policy.pretrained_path", "auto",
                                                            "--action_init", "pretrained"])
        self.assertEqual(rest, ["--policy.pretrained_path", str(pi05.base_dir_for("pretrained"))])
        self.assertEqual(pi05.TrainingConfig.launcher_flags(), ("--action_init",))
        with self.assertRaisesRegex(ValueError, "needs a value"):
            pi05.TrainingConfig().with_launcher_args(["--action_init"])

    def test_build_train_command_turns_action_init_into_the_pretrained_path(self) -> None:
        from behavior_humanoid_policy import train
        import test_train_command as ttc

        ttc.setUpModule()
        self.addCleanup(ttc.tearDownModule)
        with tempfile.TemporaryDirectory() as tmp:
            dataset = ttc.write_dataset(Path(tmp) / "ds")
            with patch.object(train, "lerobot_executable", side_effect=lambda *a: ["lerobot-train"]):
                cases = {
                    (): pi05.base_dir_for("new_projections"),
                    ("--action_init", "new_expert"): pi05.base_dir_for("new_expert"),
                    ("--action_init", "pretrained"): pi05.base_dir_for("pretrained"),
                    ("--action_init", "pretrained", "--policy.pretrained_path", "/explicit"): "/explicit",
                }
                for extra, expected in cases.items():
                    with self.subTest(extra=extra):
                        command = train.build_train_command(
                            dataset, policy="pi05", device="cpu", output_dir=Path(tmp) / "run" / "train",
                            extra_args=list(extra))
                        self.assertNotIn("--action_init", command)
                        self.assertEqual(command.count("--policy.pretrained_path"), 1)
                        self.assertEqual(command[command.index("--policy.pretrained_path") + 1], str(expected))
                # A resumed run takes the flag too (the pipeline passes the same argv) and drops it.
                checkpoint = Path(tmp) / "old" / "checkpoints" / "002000"
                (checkpoint / "pretrained_model").mkdir(parents=True)
                (checkpoint / "pretrained_model" / "train_config.json").write_text("{}")
                (checkpoint / "training_state").mkdir()
                (checkpoint / "training_state" / "training_step.json").write_text(json.dumps({"step": 2000}))
                command = train.build_train_command(
                    dataset, policy="pi05", device="cpu", output_dir=Path(tmp) / "run2" / "train",
                    extra_args=["--action_init", "new_expert", "--resume_from", str(checkpoint), "--steps", "4000"])
                self.assertNotIn("--action_init", command)

    def test_recipe_pairs_carry_action_init_and_matching_base(self) -> None:
        pairs = policy_cli_args(pi05.TrainingConfig(action_init="new_expert"))
        self.assertEqual(pairs[pairs.index("--action_init") + 1], "new_expert")
        self.assertTrue(pairs[pairs.index("--policy.pretrained_path") + 1].endswith("pi05_base_a80_newexpert"))


class PreflightVariantTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def bake(self, name: str, action_init: str | None) -> Path:
        base = self.tmp / name
        base.mkdir()
        (base / "model.safetensors").touch()
        (base / "policy_preprocessor.json").write_text(json.dumps(
            {"steps": [{"registry_name": "tokenizer_processor", "config": {"max_length": 300}}]}))
        provenance = {"max_action_dim": 80} | ({"action_init": action_init} if action_init else {})
        (base / pi05.PROVENANCE_FILENAME).write_text(json.dumps(provenance))
        return base

    def check(self, base: Path, action_init: str) -> None:
        with patch.object(pi05, "unresolved_processor_steps", return_value=[]):
            pi05.check_pretrained_source(str(base), max_action_dim=80, tokenizer_max_length=300,
                                         action_init=action_init)

    def test_matching_variant_passes_and_a_mismatch_is_refused(self) -> None:
        for action_init in pi05.ACTION_INIT_BASES:
            self.check(self.bake(action_init, action_init), action_init)
        with self.assertRaisesRegex(ValueError, "baked for action_init='new_expert'.*asks for action_init='new_projections'"):
            self.check(self.tmp / "new_expert", "new_projections")
        with self.assertRaisesRegex(ValueError, "policy.pi05.prepare_base --action-init new_projections"):
            self.check(self.tmp / "new_expert", "new_projections")
        # The bake from before the variants (pi05_base_a80 today) is the pretrained one.
        legacy = self.bake("legacy", None)
        self.check(legacy, "pretrained")
        with self.assertRaisesRegex(ValueError, "baked for action_init='pretrained'"):
            self.check(legacy, "new_projections")

    def test_missing_base_names_the_bake_command(self) -> None:
        with self.assertRaisesRegex(ValueError, r"(?s)does not exist.*--action-init new_expert --out-dir"):
            self.check(self.tmp / "nowhere", "new_expert")
        with self.assertRaisesRegex(ValueError, r"--action-init pretrained"):
            pi05.check_pretrained_source(str(pi05.base_dir_for("pretrained")).replace("checkpoints", "checkpoints_gone"),
                                         max_action_dim=80, tokenizer_max_length=300, action_init="pretrained")

    def test_preflight_checks_the_configured_variant(self) -> None:
        seen = []
        with patch.object(pi05, "check_transformers_fork"), patch.object(pi05, "check_dataset_dims"), \
                patch.object(pi05, "check_quantile_stats"), patch.object(pi05, "check_tokenizer_access"), \
                patch.object(pi05, "check_pretrained_source", side_effect=lambda path, **kw: seen.append((path, kw))):
            pi05.TrainingConfig(action_init="new_expert").preflight(self.tmp)
        self.assertEqual(seen[0][0], str(pi05.base_dir_for("new_expert")))
        self.assertEqual(seen[0][1]["action_init"], "new_expert")


class LauncherRecordsTheInitTest(unittest.TestCase):
    def test_main_preflights_the_override_and_snapshots_it(self) -> None:
        from behavior_humanoid_policy import train
        import test_train_command as ttc

        ttc.setUpModule()
        self.addCleanup(ttc.tearDownModule)
        with tempfile.TemporaryDirectory() as tmp:
            from v3_fixture import write_v3

            dataset = write_v3(Path(tmp) / "ds")
            base = Path(tmp) / "newexpert"
            base.mkdir()
            (base / pi05.PROVENANCE_FILENAME).write_text(json.dumps(
                {"action_init": "new_expert", "init_seed": 0, "revision": "22c30e5",
                 "reinitialized_tensors": ["action_in_proj.weight"], "derived_from": {"path": "/a80"}}))
            output = Path(tmp) / "run" / "train"
            seen = []
            with patch.object(pi05.TrainingConfig, "preflight", lambda self, root: seen.append(self)), \
                    patch.object(train, "lerobot_executable", side_effect=lambda *a: ["lerobot-train"]), \
                    patch.object(train.subprocess, "run", return_value=types.SimpleNamespace(returncode=0)), \
                    patch("sys.stdout"):
                with self.assertRaises(SystemExit):
                    train.main(["--dataset", str(dataset), "--policy", "pi05",
                                        "--output-dir", str(output), "--",
                                        "--action_init", "new_expert", "--policy.pretrained_path", str(base)])
            self.assertEqual((seen[0].action_init, seen[0].pretrained_path), ("new_expert", str(base)))
            snapshot = json.loads((pi05.init_path(output)).read_text())
            self.assertEqual(snapshot["action_init"], "new_expert")
            self.assertEqual(snapshot["pretrained_path"], str(base))
            self.assertEqual(snapshot["base"]["action_init"], "new_expert")
            self.assertEqual(snapshot["base"]["init_seed"], 0)
            self.assertFalse(output.exists(), "lerobot-train refuses an existing output dir")

    def test_first_init_survives_a_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "a", Path(tmp) / "b"
            first.mkdir()
            second.mkdir()
            self.assertIsNone(checkpoint_select.trained_init([first, second]))
            config = pi05.TrainingConfig(action_init="new_expert", pretrained_path="/no/such/base")
            pi05.write_init_snapshot(config, first / "train")
            (second / "train").mkdir()
            (second / "train" / pi05.INIT_SNAPSHOT).write_text('{"action_init":"pretrained"}')
            self.assertEqual(checkpoint_select.trained_init([second]), {"action_init": "pretrained"})
            init = checkpoint_select.trained_init([first, second])
            self.assertEqual((init["action_init"], init["pretrained_path"]), ("new_expert", "/no/such/base"))
            self.assertNotIn("base", init)  # no provenance to copy from a base that is not there


if __name__ == "__main__":
    unittest.main()
