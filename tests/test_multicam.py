"""Ego + two wrist cameras: dataset checks, recipe argv, XR-1 packing/prompt/serving, and
the Isaac evaluator's multi-camera render path."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
from v3_fixture import CAMERA_LEVELS, RELEASE_LEVELS, LeRobotDataset, write_v3  # noqa: E402

from behavior_humanoid_policy.policy.xr1 import model as xr1_model  # noqa: E402
from behavior_humanoid_policy.policy.gr00t import train_adapter as gr00t  # noqa: E402
from behavior_humanoid_policy.policy.psi0 import train_adapter as psi0  # noqa: E402

WRIST_KEYS = ("observation.images.wrist_left", "observation.images.wrist_right")
THREE = ("observation.images.left",) + WRIST_KEYS


class PromptTest(unittest.TestCase):
    def text(self, messages):
        return "".join(part.get("text", "<image>") for part in messages[0]["content"])

    def test_ego_only_keeps_the_text_existing_checkpoints_trained_on(self):
        for image in ("IMG", {"ego": "IMG"}):
            self.assertEqual(
                self.text(xr1_model.prompt_messages(image, "Pick it.")),
                "The following observation is captured from the robot's left eye.\n# Ego View\n"
                "<image>\nGenerate robot actions for the task:\nPick it. /no_cot",
            )

    def test_three_views_use_xpolicylabs_text_in_fixed_order(self):
        images = {"wrist_right": "R", "ego": "E", "wrist_left": "L"}
        messages = xr1_model.prompt_messages(images, "Pick it.")
        self.assertEqual(
            self.text(messages),
            "The following observations are captured from multiple views.\n# Ego View\n<image>"
            "\n# Left-Wrist View\n<image>\n# Right-Wrist View\n<image>"
            "\nGenerate robot actions for the task:\nPick it. /no_cot",
        )
        self.assertEqual([p["image"] for p in messages[0]["content"] if p["type"] == "image"],
                         ["E", "L", "R"])

    def test_instruction_ends_in_exactly_one_period_as_upstream(self):
        tail = "\nGenerate robot actions for the task:\n{} /no_cot"
        for given, expected in (("Pick it", "Pick it."), ("Pick it.", "Pick it."),
                                ("  pick it..  ", "pick it."), ("Pick it!", "Pick it!.")):
            self.assertTrue(self.text(xr1_model.prompt_messages("IMG", given)).endswith(tail.format(expected)),
                            given)
        for empty in ("", "   ", ".", " .. "):
            with self.assertRaises(ValueError):
                xr1_model.prompt_messages("IMG", empty)

    def test_unknown_or_egoless_cameras_are_refused(self):
        for names in (["wrist_left"], ["ego", "top"]):
            with self.assertRaises(ValueError):
                xr1_model.ordered_views(names)


@unittest.skipIf(LeRobotDataset is None, "needs lerobot and PyAV")
class WristDatasetTest(unittest.TestCase):
    """One wrist v3.0 dataset derived into every three-camera format."""

    @classmethod
    def setUpClass(cls):
        from behavior_humanoid_policy.policy.xr1 import convert as convert_xr1
        from behavior_humanoid_policy.policy.psi0 import convert as convert_psi0
        from behavior_humanoid_policy.policy.gr00t import convert as convert_gr00t

        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls.tmp.name)
        write_v3(root / "v3", episodes=[[0] * 5, [0] * 8], img_size=224, cameras=RELEASE_LEVELS)
        convert_gr00t.convert_session(root / "v3", root / "gr00t")
        convert_psi0.convert_session(root / "v3", root / "psi0")
        convert_xr1.convert_session(root / "v3", root / "xr1")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_derived_datasets_keep_only_three_views(self):
        gr00t.check_dataset(self.root / "gr00t")
        psi0.check_dataset(self.root / "psi0", action_dim=80, odim=48)
        for name, first in (("gr00t", "left"), ("psi0", "egocentric")):
            info = json.loads((self.root / name / "meta/info.json").read_text())
            views = [key for key, spec in info["features"].items() if spec["dtype"] == "video"]
            self.assertEqual(views, [f"observation.images.{first}", *WRIST_KEYS])
            self.assertEqual(len(list((self.root / name / "videos").rglob("*.mp4"))), 6)

    def test_reject_cached_four_view_conversions(self):
        from behavior_humanoid_policy.data.lerobot_v3 import derived_mismatch

        for name in ("gr00t", "psi0", "xr1"):
            derived = self.root / name
            self.assertIsNone(derived_mismatch(self.root / "v3", derived))
            with tempfile.TemporaryDirectory() as tmp:
                cache = Path(tmp)
                (cache / "meta").mkdir()
                (cache / "conversion_manifest.json").write_bytes((derived / "conversion_manifest.json").read_bytes())
                info = json.loads((derived / "meta/info.json").read_text())
                info["features"]["observation.images.right"] = {"dtype": "video"}
                (cache / "meta/info.json").write_text(json.dumps(info))
                self.assertIn("wrists", derived_mismatch(self.root / "v3", cache))

    def test_direct_training_decodes_only_the_three_wrist_views(self):
        from behavior_humanoid_policy.training.noise import lerobot_wrist_views

        root = self.root / "v3"
        info = (root / "meta/info.json").read_bytes()
        with lerobot_wrist_views():
            dataset = LeRobotDataset("local/v3", root=root, video_backend="pyav", delta_timestamps={k: [0.0] for k in THREE})
            self.assertEqual(dataset.meta.camera_keys, list(THREE))
            self.assertNotIn("observation.images.right", dataset.meta.stats)
            frame = dataset[0]
            self.assertNotIn("observation.images.right", frame)
            for key in THREE:
                self.assertAlmostEqual(float(frame[key].float().mean()) * 255, CAMERA_LEVELS[key], delta=3)
        self.assertEqual((root / "meta/info.json").read_bytes(), info)
        self.assertEqual(set(LeRobotDataset("local/v3", root=root).meta.video_keys), set(RELEASE_LEVELS))

    def test_xr1_packs_every_camera_and_its_loader_prompts_all_three(self):
        from behavior_humanoid_policy.policy.xr1 import train_adapter as xr1
        from behavior_humanoid_policy.policy.xr1.dataset import Xr1Dataset
        from behavior_humanoid_policy.data.episode_video import EpisodeImages

        out = self.root / "xr1"
        info = xr1.check_dataset(out, check_files=True)
        self.assertEqual(info["cameras"], ["ego", "wrist_left", "wrist_right"])
        annotation = json.loads((out / "episodes/episode_000000.json").read_text())
        self.assertEqual(set(annotation["videos"]), {"ego", "wrist_left", "wrist_right"})

        class Reader:  # decord stand-in over the same mp4
            def __init__(self, path):
                self.images = EpisodeImages(path, n_rows=5)

            def __getitem__(self, i):
                return types.SimpleNamespace(asnumpy=lambda: self.images.frame(i))

        dataset = Xr1Dataset(out, augment=False)
        dataset._video = lambda name: Reader(out / name)
        sample = dataset[2]
        images = [p["image"] for p in sample["messages"][0]["content"] if p["type"] == "image"]
        self.assertEqual(len(images), 3)
        for image, view in zip(images, ("observation.images.left",) + WRIST_KEYS):
            self.assertAlmostEqual(float(np.asarray(image).mean()), CAMERA_LEVELS[view], delta=3)

    def test_xr1_backend_maps_observation_keys_to_views(self):
        from behavior_humanoid_policy.serving.backends.xr1_backend import Xr1Backend

        backend = Xr1Backend.__new__(Xr1Backend)
        backend.cameras = ["ego", "wrist_left", "wrist_right"]
        backend.image_keys = THREE
        frame = np.zeros((224, 224, 3), np.uint8)
        views = backend.views({key: frame for key in THREE})
        self.assertEqual(list(views), backend.cameras)
        with self.assertRaisesRegex(ValueError, "needs cameras"):
            backend.views(frame)  # one ego image for a three-camera checkpoint


class IsaacWristRenderTest(unittest.TestCase):
    def test_render_policy_images_resizes_each_camera_from_one_render(self):
        import policy_eval_isaac as isaac

        bridge = isaac.IsaacBridge("py", "/repo", (424, 240), None, "follow", False, wrist=True)
        bridge._booted = True
        stereo = np.full((240, 848, 3), 10, np.uint8)
        wrist = {"left": np.full((240, 424, 3), 100, np.uint8), "right": np.full((240, 424, 3), 200, np.uint8)}
        calls = []

        def fake_call(header, _timeout):
            calls.append(header)
            reply = {"ok": True, "stereo_shape": list(stereo.shape), "third_shape": None,
                     "wrist_shapes": {side: list(f.shape) for side, f in wrist.items()}}
            return reply, stereo.tobytes() + wrist["left"].tobytes() + wrist["right"].tobytes()

        bridge._call = fake_call
        env = types.SimpleNamespace(
            data=types.SimpleNamespace(time=0.0), step_count=0,
            get_robot_link_poses=lambda: {}, get_obj_states=lambda: {},
            get_success_metrics=lambda: {})
        pes = types.SimpleNamespace(reset_trial_state=lambda *a, **k: None)
        isaac._install(pes, bridge)
        images = pes.render_policy_images(env, THREE)
        self.assertEqual(len(calls), 1)  # one render serves every camera
        self.assertTrue(calls[0]["want_wrist"])
        for key, level in zip(THREE, (10, 100, 200)):
            self.assertEqual(images[key].shape, (224, 224, 3))
            self.assertEqual(int(images[key].mean()), level)

    def test_boot_asks_for_the_left_eye_only(self):
        """The policy reads the left ZED eye alone, so the right is not rendered."""
        import policy_eval_isaac as isaac

        bridge = isaac.IsaacBridge("py", "/repo", (424, 240), (320, 180), "follow", True, wrist=True, eyes="left")
        calls = []
        bridge._call = lambda header, _timeout: (calls.append(header), ({"ok": True}, b""))[1]
        env = types.SimpleNamespace(scene_xml_text="<mujoco/>", get_rest_poses=lambda: {})
        bridge._boot(env)
        self.assertEqual((calls[0]["eyes"], calls[0]["res3"]), ("left", [320, 180]))

    def test_stereo_checkpoint_gets_each_eye_from_one_render(self):
        import policy_eval_isaac as isaac

        bridge = isaac.IsaacBridge("py", "/repo", (640, 360), None, "follow", False, eyes="both")
        bridge._booted = True
        stereo = np.concatenate([np.full((360, 640, 3), 30, np.uint8), np.full((360, 640, 3), 70, np.uint8)], axis=1)
        calls = []
        bridge._call = lambda header, _timeout: (
            calls.append(header),
            ({"ok": True, "stereo_shape": list(stereo.shape), "third_shape": None}, stereo.tobytes()))[1]
        env = types.SimpleNamespace(
            data=types.SimpleNamespace(time=0.0), step_count=0,
            get_robot_link_poses=lambda: {}, get_obj_states=lambda: {},
            get_success_metrics=lambda: {})
        pes = types.SimpleNamespace(reset_trial_state=lambda *a, **k: None)
        isaac._install(pes, bridge)
        images = pes.render_policy_images(env, ("observation.images.left", "observation.images.right"))
        self.assertEqual(len(calls), 1)
        self.assertEqual({k: (v.shape, int(v.mean())) for k, v in images.items()},
                         {"observation.images.left": ((224, 224, 3), 30),
                          "observation.images.right": ((224, 224, 3), 70)})
        bridge.eyes = "left"  # the server repeats the left eye then: never feed it as the right
        with self.assertRaisesRegex(ValueError, "both ZED eyes"):
            pes.render_policy_images(env, ("observation.images.left", "observation.images.right"))

    def test_auto_keeps_tiled_rendering_for_training(self):
        import policy_eval_isaac as isaac

        self.assertEqual(isaac.ego_eyes("auto")[0], "both")
        self.assertEqual(isaac.ego_eyes("left"), ("left", "--eyes"))

    def test_auto_wrist_reads_each_backends_checkpoint_config(self):
        import policy_eval_isaac as isaac

        layouts = {
            "lerobot": ("train/checkpoints/last/pretrained_model/config.json",
                        {"input_features": {k: {"shape": [3, 224, 224]} for k in THREE}}),
            "gr00t": ("checkpoint-100/processor_config.json",
                      {"processor_kwargs": {"modality_configs": {"new_embodiment": {
                          "video": {"modality_keys": ["left", "wrist_left", "wrist_right"]}}}}}),
            "dreamzero": ("checkpoint-10/experiment_cfg/conf.yaml",
                          {"modality_keys": ["video.left", "video.wrist_left", "video.wrist_right"]}),
            "xr1": ("checkpoint-10/run_config.json", {"cameras": ["ego", "wrist_left", "wrist_right"]}),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, (relative, payload) in layouts.items():
                with self.subTest(backend=name):
                    path = Path(tmp) / name / relative
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps(payload))
                    self.assertEqual(isaac.checkpoint_wrist_config(Path(tmp) / name), path)
            ego = Path(tmp) / "ego" / "pretrained_model" / "config.json"
            ego.parent.mkdir(parents=True)
            ego.write_text(json.dumps({"input_features": {"observation.images.left": {}}}))
            self.assertIsNone(isaac.checkpoint_wrist_config(ego.parent))
            psi0_run = Path(tmp) / "psi0"
            (psi0_run / "checkpoints" / "ckpt_10").mkdir(parents=True)
            (psi0_run / "run_config.json").write_text(json.dumps({"data": {"transform": {"repack": {
                "image_keys": ["observation.images.egocentric", "observation.images.wrist_left"]}}}}))
            self.assertIsNotNone(isaac.checkpoint_wrist_config(psi0_run / "checkpoints"))
            self.assertEqual(
                isaac.checkpoint_wrist_config(psi0_run / "checkpoints" / "ckpt_10"),
                psi0_run / "run_config.json",
            )

    def test_psi0_checkpoint_lookup_stays_within_its_run_and_size_limit(self):
        import policy_eval_isaac as isaac

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "psi0"
            checkpoint = run / "checkpoints" / "ckpt_10"
            checkpoint.mkdir(parents=True)
            config = run / "run_config.json"
            config.write_text(json.dumps({"image_keys": ["observation.images.egocentric"]}))
            sibling = Path(tmp) / "other_run"
            sibling.mkdir()
            (sibling / "run_config.json").write_text(json.dumps({"image_keys": list(THREE)}))
            self.assertIsNone(isaac.checkpoint_wrist_config(checkpoint))
            config.write_text(json.dumps({"image_keys": list(THREE)}))
            self.assertIsNone(isaac.checkpoint_wrist_config(checkpoint, max_bytes=1))

    def test_without_wrist_mode_a_wrist_checkpoint_fails_with_the_fix(self):
        import policy_eval_isaac as isaac

        bridge = isaac.IsaacBridge("py", "/repo", (640, 360), None, "follow", False)
        with self.assertRaisesRegex(RuntimeError, "--wrist"):
            bridge.wrist_frames(types.SimpleNamespace())


if __name__ == "__main__":
    unittest.main()


class WristTrainingDefaultsTest(unittest.TestCase):

    def dataset(self, root: Path, keys) -> Path:
        (root / "meta").mkdir(parents=True)
        features = {k: {"dtype": "video", "shape": [224, 224, 3]} for k in keys}
        features.update({"observation.state": {"dtype": "float32", "shape": [48]},
                         "action": {"dtype": "float32", "shape": [80]}})
        (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "features": features, "total_frames": 1000}))
        return root

    def test_direct_training_requires_both_wrists_and_uses_accelerate(self):
        from behavior_humanoid_policy.policy import TRAINING_CONFIGS
        from behavior_humanoid_policy.train import build_train_command

        with tempfile.TemporaryDirectory() as tmp:
            ego = self.dataset(Path(tmp) / "ego", ["observation.images.left"])
            wrist = self.dataset(Path(tmp) / "wrist", THREE)
            for policy in ("act", "diffusion"):
                with self.subTest(policy=policy):
                    recipe = TRAINING_CONFIGS[policy]
                    batch, lr = (992, 1.97e-5) if policy == "act" else (800, 2.04e-4)
                    with self.assertRaisesRegex(ValueError, "wrist_left"):
                        build_train_command(ego, policy=policy, device="cpu", output_dir=Path(tmp) / "o")
                    multi = build_train_command(wrist, policy=policy, device="cpu", output_dir=Path(tmp) / "o")
                    value = lambda cmd, flag: cmd[cmd.index(flag) + 1]
                    self.assertEqual(value(multi, "--batch_size"), str(batch))
                    self.assertEqual(value(multi, "--steps"), str(recipe.for_dataset(wrist).steps_for_epochs(1000)))
                    self.assertEqual(Path(multi[0]).name, "accelerate")
                    self.assertEqual(value(multi, "--num_processes"), "4")
                    port = int(value(multi, "--main_process_port"))
                    self.assertNotEqual(port, 29500)
                    self.assertTrue(1024 <= port <= 65535)
                    self.assertEqual(recipe.for_dataset(wrist).epochs, recipe().epochs)
                    self.assertEqual(value(multi, "--policy.optimizer_lr"), str(lr))
                    # The plain field default (recipe()) is no run's rate any more.
                    self.assertNotEqual(value(multi, "--policy.optimizer_lr"), str(recipe().optimizer_lr))
                    explicit = build_train_command(wrist, policy=policy, device="cpu", output_dir=Path(tmp) / "o",
                                                   extra_args=["--steps", "7"])
                    self.assertEqual(value(explicit, "--steps"), "7")
                    self.assertEqual(explicit.count("--steps"), 1)
