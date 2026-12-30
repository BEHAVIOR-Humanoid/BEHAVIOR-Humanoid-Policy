from __future__ import annotations

from contextlib import redirect_stderr
import importlib.util
import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

_spec = importlib.util.spec_from_file_location(
    "policy_eval_isaac", REPO / "scripts" / "policy_eval_isaac.py")
policy_eval_isaac = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(policy_eval_isaac)


class FakeBridge:
    """Stands in for the render subprocess: one stereo frame, one third-person frame."""

    def __init__(self, width: int = 640, height: int = 360) -> None:
        # Stereo is the two eyes side by side, so the left half is the policy's view.
        self.stereo = np.zeros((height, width * 2, 3), dtype=np.uint8)
        self.stereo[:, :width] = 7
        self.third = np.zeros((540, 960, 3), dtype=np.uint8)
        self.calls = 0
        self.trials = 0

    def frames(self, env):
        self.calls += 1
        return self.stereo, self.third

    def new_trial(self, texture_sets=None):
        self.trials += 1


def fake_pes() -> types.ModuleType:
    module = types.ModuleType("behavior_humanoid.rollout.policy_eval_sync")

    def render_left_policy_image(env):
        return np.zeros((224, 224, 3), dtype=np.uint8)

    module.render_left_policy_image = render_left_policy_image
    module.render_inference_video_frames = lambda env: (None, None)
    module.reset_trial_state = lambda *a, **k: None
    module.resolve_checkpoint_dir = lambda *a, **k: None
    module.infer_checkpoint_hz = lambda *a, **k: 50
    module.LeRobotRuntime = type("LeRobotRuntime", (), {})
    return module


class InstallTest(unittest.TestCase):
    def test_defaults_to_lerobots_224_square(self) -> None:
        pes, bridge = fake_pes(), FakeBridge()
        policy_eval_isaac._install(pes, bridge)
        self.assertEqual(pes.render_left_policy_image(None).shape, (224, 224, 3))

    def test_honours_a_backends_own_geometry(self) -> None:
        """Older checkpoints preserve their saved rectangular geometry."""
        pes, bridge = fake_pes(), FakeBridge()
        policy_eval_isaac._install(pes, bridge, policy_size=(240, 320))
        self.assertEqual(pes.render_left_policy_image(None).shape, (240, 320, 3))

    def test_scalar_resize_receives_native_aspect_ratio(self) -> None:
        pes, bridge = fake_pes(), FakeBridge()
        policy_eval_isaac._install(pes, bridge, policy_size=None)
        self.assertEqual(pes.render_left_policy_image(None).shape, (360, 640, 3))

    def test_policy_image_comes_from_the_left_eye(self) -> None:
        pes, bridge = fake_pes(), FakeBridge()
        policy_eval_isaac._install(pes, bridge)
        frame = pes.render_left_policy_image(None)
        # The right half is 0 and the left is 7; a bad split would average toward 0.
        self.assertEqual(int(frame.min()), 7, "policy image picked up the right eye")

    def test_video_and_policy_share_one_render(self) -> None:
        """One RTX pass per tick. The bridge caches; _install must not force a second."""
        pes, bridge = fake_pes(), FakeBridge()
        policy_eval_isaac._install(pes, bridge)
        pes.render_left_policy_image(None)
        pes.render_inference_video_frames(None)
        self.assertEqual(bridge.calls, 2, "each entry point asks the bridge exactly once")


class DirectEntryPointTest(unittest.TestCase):
    def test_each_direct_cli_uses_the_isaac_bridge(self):
        for suffix in ("rollout.lerobot_eval", "policy.psi0.eval_adapter", "policy.gr00t.eval_adapter", "policy.xr1.eval_adapter",
                       "policy.dreamzero.eval_adapter"):
            shim = "behavior_humanoid_policy." + suffix
            with self.subTest(shim=shim), mock.patch.dict(os.environ, {}, clear=True):
                entry = importlib.import_module(shim)
                bridge = mock.Mock(return_value=37)
                with mock.patch("runpy.run_path", return_value={"main": bridge}) as load:
                    self.assertEqual(entry.main(["--checkpoint", "/config"]), 37)
                load.assert_called_once_with(str(REPO / "scripts/policy_eval_isaac.py"))
                bridge.assert_called_once_with(["--policy-shim", shim, "--checkpoint", "/config"])

    def test_bridge_rejects_renderer_overrides_before_importing_the_simulator(self):
        for flags, env in ((["--renderer", "isaac"], {}), (["--renderer=mujoco"], {}),
                           ([], {"RENDERER": "mujoco"})):
            with self.subTest(flags=flags, env=env), mock.patch.dict(os.environ, env, clear=True):
                errors = io.StringIO()
                with redirect_stderr(errors), self.assertRaises(SystemExit) as error:
                    policy_eval_isaac.main(flags)
                self.assertEqual(error.exception.code, 2)
                self.assertIn("renderer", errors.getvalue().split("error:")[-1].lower())


class ShimCompositionTest(unittest.TestCase):
    def run_shim(self, shim, argv, evaluate, **environ):
        pes, bridge = fake_pes(), FakeBridge()
        pes.EXPECTED_CONTROL_HZ = 50
        pes.run_trial = lambda *args, **kwargs: None
        pes.parse_args = lambda args: None
        if shim is None:
            pes.main = lambda args: evaluate(pes, args, None)
        else:
            pes.main = lambda args, *, runtime: evaluate(pes, args, runtime)
        self.bridge = bridge
        bridge.start, bridge.stop = mock.Mock(), mock.Mock()
        simulator = types.ModuleType("behavior_humanoid")
        simulator.rollout = types.ModuleType("behavior_humanoid.rollout")
        simulator.rollout.policy_eval_sync = pes
        modules = {"behavior_humanoid": simulator, "behavior_humanoid.rollout": simulator.rollout,
                   "behavior_humanoid.rollout.policy_eval_sync": pes}
        with (mock.patch.dict(sys.modules, modules), mock.patch.object(sys, "path", sys.path.copy()),
              mock.patch.dict(os.environ, environ, clear=True), mock.patch.object(policy_eval_isaac, "_BRIDGE", None),
              mock.patch.object(policy_eval_isaac, "trial_texture_sets", return_value=None),
              mock.patch.object(policy_eval_isaac, "IsaacBridge", return_value=bridge)):
            flags = [] if shim is None else ["--policy-shim", shim.__name__]
            policy_eval_isaac.main(["--isaac-python", sys.executable, "--bh-repo-root", str(REPO), *flags, *argv])
        return bridge

    def test_standalone_forwards_checkpoint_without_a_runtime(self):
        def evaluate(pes, argv, runtime):
            self.assertIsNone(runtime)
            self.assertEqual(argv, ["--checkpoint", "raw/path", "--check", "foo"])

        self.run_shim(None, ["--checkpoint=raw/path", "--check", "foo", "--cam", "fix",
                             "--ey", "left", "--isaac-w", "424"], evaluate)

    def test_psi0_uses_the_last_checkpoint_for_both_pixels_and_model(self):
        from test_psi0_eval import write_run
        from behavior_humanoid_policy.policy.psi0 import eval_adapter

        for resize, expected in [((224, 224), (224, 224, 3)), ((240, 320), (240, 320, 3)), (256, (360, 640, 3))]:
            with self.subTest(size=resize), tempfile.TemporaryDirectory() as tmp:
                run = write_run(Path(tmp).resolve(), resize=resize)
                ckpt = run / "checkpoints" / "ckpt_100"

                def evaluate(pes, argv, runtime):
                    self.assertEqual(argv[argv.index("--checkpoint") + 1], str(ckpt))
                    self.assertEqual(runtime.model_dir, run)
                    self.assertEqual(argv[argv.index("--check") + 1], "foo")
                    frame = pes.render_left_policy_image(None)
                    self.assertEqual(frame.shape, expected)
                    self.assertEqual(int(frame.min()), 7)

                self.run_shim(eval_adapter, ["--checkpoint", "discard", f"--checkpoint={ckpt}", "--check", "foo"],
                              evaluate)

    def test_remote_handle_and_settle_start_only_one_trial(self):
        from behavior_humanoid_policy.rollout import custom_eval

        def evaluate(pes, argv, runtime):
            self.assertEqual(runtime.model_dir, Path("out").resolve())
            self.assertTrue(runtime.direct)
            self.assertEqual(runtime.hz, 50)
            env = types.SimpleNamespace(step=lambda *args: (False, {}), get_pos=dict)
            actor = types.SimpleNamespace(settle_target=lambda state: np.zeros(29))
            pes.reset_trial_state(env, actor, None, None, seed=7)

        for ticks, renders in ((0, 0), (2, 0), (2, 1)):
            with self.subTest(ticks=ticks, renders=renders):
                bridge = self.run_shim(
                    custom_eval, ["--checkpoint", "out", "--out", "out"], evaluate,
                    POLICY_BACKEND="custom", BODY_CONTROL="joint", BHP_CUSTOM_FACTORY="example.remote:load",
                    BHP_SETTLE_TICKS=str(ticks), BHP_SETTLE_RENDER_TICKS=str(renders))
                self.assertEqual(bridge.trials, 1)
                self.assertEqual(bridge.calls, renders)

    def test_invalid_rate_fails_before_renderer_start(self):
        from behavior_humanoid_policy.policy.psi0 import eval_adapter

        for rate in (51, True):
            with (self.subTest(rate=rate),
                  mock.patch.object(eval_adapter, "runtime_factory", return_value=types.SimpleNamespace(hz=rate)),
                  self.assertRaisesRegex(ValueError, "frequency")):
                self.run_shim(eval_adapter, ["--checkpoint", "invalid"], self.fail)
            self.bridge.start.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class TrainingBouncesTest(unittest.TestCase):
    """A rollout lights the scene with the bounce count its training frames used."""

    def setUp(self) -> None:
        import json
        import tempfile

        self.json = json
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def dataset(self, name: str, **manifest) -> Path:
        path = self.root / "data" / name
        path.mkdir(parents=True)
        (path / "conversion_manifest.json").write_text(self.json.dumps(manifest))
        return path

    def checkpoint(self, dataset: Path, layout: str = "train/checkpoints/025000/pretrained_model") -> Path:
        run = self.root / "runs" / f"run_{dataset.name}"
        (run / "train").mkdir(parents=True)
        (run / "train" / "status.json").write_text(self.json.dumps({"dataset_dir": str(dataset)}))
        checkpoint = run / layout
        checkpoint.mkdir(parents=True)
        return checkpoint

    def test_teleop_rgb_mp4_gets_kits_preset(self) -> None:
        ckpt = self.checkpoint(self.dataset("teleop", wrist=False))
        self.assertEqual(policy_eval_isaac.training_render_bounces(ckpt)[0], 3)

    def test_replay_renders_get_ten(self) -> None:
        for flags in ({"ego_from_replay": True}, {"wrist": True}):
            with self.subTest(flags=flags):
                ckpt = self.checkpoint(self.dataset("_".join(flags), **flags))
                self.assertEqual(policy_eval_isaac.training_render_bounces(ckpt)[0], 10)

    def test_derived_dataset_reads_its_lerobot_source(self) -> None:
        source = self.dataset("v3", ego_from_replay=True)
        xr1 = self.dataset("xr1", input=str(source))  # XR1's manifest omits the flags
        ckpt = self.checkpoint(xr1, layout="train/checkpoint-2000")
        self.assertEqual(policy_eval_isaac.training_render_bounces(ckpt)[0], 10)

    def test_unknown_dataset_is_reported_not_guessed(self) -> None:
        ckpt = self.root / "loose" / "checkpoint"
        ckpt.mkdir(parents=True)
        bounces, reason = policy_eval_isaac.training_render_bounces(ckpt)
        self.assertIsNone(bounces)
        self.assertIn("not found", reason)

    def test_ego_renders_at_the_training_frames_size(self) -> None:
        for flags in ({"ego_from_replay": True}, {"wrist": True}):
            with self.subTest(flags=flags):
                ckpt = self.checkpoint(self.dataset("ego_" + "_".join(flags), **flags))
                self.assertEqual(policy_eval_isaac.training_ego_resolution(ckpt)[0], (424, 240))
        # rgb.mp4 is the two 424x240 ZED eyes side by side (848x240) in every raw drop.
        ckpt = self.checkpoint(self.dataset("ego_teleop", wrist=False))
        res, reason = policy_eval_isaac.training_ego_resolution(ckpt)
        self.assertEqual(res, (424, 240))
        self.assertIn("rgb.mp4", reason)
        # A checkpoint pulled from the Hub has no dataset on this machine: the pipeline's 424x240.
        loose = self.root / "hub" / "checkpoints" / "52k" / "pretrained_model"
        loose.mkdir(parents=True)
        res, reason = policy_eval_isaac.training_ego_resolution(loose)
        self.assertEqual(res, (424, 240))
        self.assertIn("not found", reason)

    def test_rollout_resolution_choice(self) -> None:
        teleop = self.checkpoint(self.dataset("ego_teleop_choice", wrist=False))
        choose = policy_eval_isaac.ego_resolution
        self.assertEqual(choose(False, teleop)[0], (424, 240))
        self.assertEqual(choose(True, teleop)[0], policy_eval_isaac.WRIST_RES)
        # An explicit size wins, and a half-given one keeps the default's other half.
        self.assertEqual(choose(True, teleop, 800, 450),
                         ((800, 450), "--isaac-width/--isaac-height"))
        self.assertEqual(choose(False, teleop, None, 300)[0], (424, 300))


class RenderServerEnvTest(unittest.TestCase):
    def setUp(self) -> None:
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "Behavior-Humanoid"
        mechanisms = self.root / "bhddl" / "bhddl" / "mechanisms"
        mechanisms.mkdir(parents=True)
        (self.root / "bhddl" / "setup.py").write_text("")
        (self.root / "bhddl" / "bhddl" / "__init__.py").write_text("")
        (mechanisms / "__init__.py").write_text("")
        (mechanisms / "liquid_mesh.py").write_text("OK = True\n")
        (self.root / "behavior_humanoid").mkdir()
        (self.root / "behavior_humanoid" / "__init__.py").write_text("")

    def imports(self, env: dict, module: str) -> bool:
        """Whether ``module`` imports with ``env``. ``-S`` leaves site-packages out, as the
        render env has no bhddl installed (this test's env may)."""
        import subprocess
        run = subprocess.run([sys.executable, "-S", "-c", f"import {module}"], env=env, cwd="/",
                             capture_output=True, text=True)
        return run.returncode == 0

    def test_liquid_meshes_and_the_simulator_import(self) -> None:
        env = policy_eval_isaac.render_server_env(str(self.root), {"PATH": "/usr/bin:/bin"})
        self.assertEqual(env["PYTHONPATH"].split(":")[:2], [str(self.root / "bhddl"), str(self.root)])
        self.assertEqual(env["BH_ROOT"], str(self.root))
        self.assertTrue(self.imports(env, "bhddl.mechanisms.liquid_mesh"))
        self.assertTrue(self.imports(env, "behavior_humanoid"))
        self.assertFalse(self.imports({"PATH": "/usr/bin:/bin", "PYTHONPATH": str(self.root)},
                                      "bhddl.mechanisms.liquid_mesh"))

    def test_evaluator_source_path_is_private_to_the_evaluator(self):
        env = policy_eval_isaac.render_server_env(str(self.root), {
            "PYTHONPATH": "/policy/src:/external", "BHP_RENDER_PYTHONPATH": "/external"})
        self.assertEqual(env["PYTHONPATH"], f"{self.root / 'bhddl'}:{self.root}:/external")
        self.assertNotIn("BHP_RENDER_PYTHONPATH", env)

    def test_keeps_an_inherited_pythonpath_and_the_eula_choice(self) -> None:
        env = policy_eval_isaac.render_server_env(
            str(self.root), {"PYTHONPATH": "/x:/y", "OMNI_KIT_ACCEPT_EULA": "NO"})
        self.assertEqual(env["PYTHONPATH"], f"{self.root / 'bhddl'}:{self.root}:/x:/y")
        self.assertEqual(env["OMNI_KIT_ACCEPT_EULA"], "NO")
        self.assertEqual(policy_eval_isaac.render_server_env(str(self.root), {})["OMNI_KIT_ACCEPT_EULA"], "YES")


_server_spec = importlib.util.spec_from_file_location(
    "isaac_render_server", REPO / "scripts" / "isaac_render_server.py")
isaac_render_server = importlib.util.module_from_spec(_server_spec)
_server_spec.loader.exec_module(isaac_render_server)


class FakeIsaacRenderer:
    """Records the calls the render server makes; eyes are 2x2 images."""

    def __init__(self, max_dt=0.02):
        self.calls = []
        self.max_dt = max_dt

    def write_pose(self, links, objs):
        self.calls.append(("write_pose",))

    def update_lights(self, lights):
        self.calls.append(("lights", lights))

    def update_appearance(self, appearance):
        self.calls.append(("appearance", appearance))

    def reset_appearance(self):
        self.calls.append(("reset_appearance",))

    def reset_flow(self):
        self.calls.append(("reset_flow",))
        return self.max_dt

    def render_flow_frame(self, burners, dt):
        self.calls.append(("flow", dict(burners), round(dt, 6)))
        return np.zeros((2, 2, 3), np.uint8), np.ones((2, 2, 3), np.uint8)

    def render_stereo(self):
        self.calls.append(("stereo",))
        return np.zeros((2, 4, 3), np.uint8)

    def apply_texture_sets(self, sets):
        self.calls.append(("textures", dict(sets)))


class RenderServerFlowTest(unittest.TestCase):
    """Stove flames and the patty's sear, as the training replays drew them (BHP_RENDER_FLOW)."""

    def server(self, flow):
        server = isaac_render_server._Engine()
        server.engine, server.emit_third, server.flow = FakeIsaacRenderer(), False, flow
        server._warm = server.WARMUP_PASSES
        if flow:
            server._start_trial_look()  # what boot does
        return server

    def render(self, server, **header):
        reply, blob = server.render({"links": {}, "objs": {}, **header})
        self.assertEqual(reply["stereo_shape"], [2, 4, 3])
        return reply

    def test_off_renders_as_before(self):
        server = self.server(flow=False)
        self.render(server, burners={"stove": [True]}, appearance={"patty": {}}, time=0.0)
        self.assertEqual(server.engine.calls, [("write_pose",)] + [("stereo",)] * 4)

    def test_flames_follow_the_simulated_clock(self):
        server = self.server(flow=True)
        engine = server.engine
        self.assertEqual(engine.calls, [("reset_flow",), ("reset_appearance",)])
        lit, dark = {"stove": [True]}, {"stove": [False]}
        sear = {"patty": {"faces": {"top": 0.5, "bottom": 0.0}}}
        engine.calls.clear()
        self.render(server, burners=lit, appearance=sear, time=0.0)
        # Sear first, then three frozen warm-up passes, then one 50 Hz step.
        self.assertEqual(engine.calls, [("write_pose",), ("appearance", sear)]
                         + [("flow", lit, 0.0)] * 3 + [("flow", lit, 0.02)])
        engine.calls.clear()
        self.render(server, burners=dark, time=0.02)
        self.assertEqual(engine.calls, [("write_pose",), ("appearance", {}), ("flow", dark, 0.02)])
        engine.calls.clear()
        # 50 ms at a 20 ms solver step: three steps, the new controls only on the last.
        self.render(server, burners=lit, time=0.07)
        self.assertEqual([c for c in engine.calls if c[0] == "flow"],
                         [("flow", dark, 0.016667), ("flow", dark, 0.016667), ("flow", lit, 0.016667)])

    def test_a_new_trial_starts_flames_sear_and_clock_afresh(self):
        server = self.server(flow=True)
        self.render(server, burners={"stove": [True]}, time=5.0)
        server.engine.calls.clear()
        server.reset_camera()
        self.assertEqual(server.engine.calls, [("reset_flow",), ("reset_appearance",)])
        server.engine.calls.clear()
        self.render(server, burners={}, time=0.0)
        self.assertEqual([c for c in server.engine.calls if c[0] == "flow"][-1], ("flow", {}, 0.02))

    def test_a_new_trial_reskins_the_scene_in_place(self):
        server = self.server(flow=False)
        server.new_trial({"Chair176": 3})
        self.assertEqual(server.engine.calls, [("textures", {"Chair176": 3})])
        server.engine.calls.clear()
        server.new_trial(None)  # no draw sent: the textures stay as they are
        self.assertEqual(server.engine.calls, [])

    def test_the_client_flag_is_on_unless_turned_off(self):
        self.assertTrue(policy_eval_isaac.render_flow_enabled({}))
        self.assertFalse(policy_eval_isaac.render_flow_enabled({"BHP_RENDER_FLOW": "0"}))
        self.assertTrue(policy_eval_isaac.render_flow_enabled({"BHP_RENDER_FLOW": "1"}))

    def test_the_client_sends_flames_and_sear_only_when_on(self):
        class Env:
            data = types.SimpleNamespace(time=1.25)
            step_count = 7

            def get_success_metrics(self):
                return {"lights": {"lamp": 1.0}, "appearance": {"patty": 0.4},
                        "burners": {"ring_0": True}}

            def get_robot_link_poses(self):
                return {}

            def get_obj_states(self):
                return {}

        for on in (False, True):
            with self.subTest(flow=on):
                bridge = policy_eval_isaac.IsaacBridge(
                    "python", "/bh", (424, 240), (640, 360), "follow", emit_third=False)
                bridge.flow = on
                bridge._booted = True
                sent = []

                def call(header, timeout, sent=sent):
                    sent.append(header)
                    return {"stereo_shape": [1, 2, 3]}, bytes(6)

                bridge._call = call
                bridge.frames(Env())
                (request,) = sent
                self.assertEqual(request["lights"], {"lamp": 1.0})
                flow_keys = {"appearance", "burners", "time"} & set(request)
                if on:
                    self.assertEqual((request["appearance"], request["burners"], request["time"]),
                                     ({"patty": 0.4}, {"ring_0": True}, 1.25))
                else:
                    self.assertEqual(flow_keys, set())


class NewTrialTest(unittest.TestCase):
    """TaskEnv.reset keeps env.data.time and step_count running, so only an explicit
    new_trial tells the bridge that the frame it cached belongs to the previous trial."""

    class Env:
        def __init__(self):
            self.data = types.SimpleNamespace(time=130.0)
            self.step_count = 6500

        def get_success_metrics(self):
            return {}

        def get_robot_link_poses(self):
            return {}

        def get_obj_states(self):
            return {}

    def bridge(self):
        bridge = policy_eval_isaac.IsaacBridge(
            "python", "/bh", (2, 1), None, "follow", emit_third=False)
        bridge._booted = True
        sent = []
        level = [0]

        def call(header, timeout):
            sent.append(header["op"])
            if header["op"] != "render":
                return {"ok": True}, b""
            level[0] += 1  # each render returns a frame of its own
            return {"stereo_shape": [1, 4, 3]}, bytes([level[0]]) * 12

        bridge._call = call
        return bridge, sent

    def test_a_new_trial_renders_afresh_at_the_same_clock(self):
        bridge, sent = self.bridge()
        env = self.Env()
        last, _ = bridge.frames(env)
        self.assertIs(bridge.frames(env)[0], last)  # same tick: served from the cache
        bridge.new_trial()                          # the env was reset; its clock was not
        first, _ = bridge.frames(env)
        self.assertEqual(sent, ["render", "reset", "render"])
        self.assertEqual((int(last[0, 0, 0]), int(first[0, 0, 0])), (1, 2))

    def test_before_the_server_boots_nothing_is_sent(self):
        bridge, sent = self.bridge()
        bridge._booted = False
        bridge.new_trial()
        self.assertEqual(sent, [])

    def test_the_evaluators_reset_starts_the_trial(self):
        order = []
        pes = fake_pes()

        def reset_trial_state(env, *args, seed):
            order.append(("reset", env, seed))
            return "reset done"

        pes.reset_trial_state = reset_trial_state
        bridge = FakeBridge()
        bridge.new_trial = lambda texture_sets=None: order.append(("new_trial", texture_sets))
        policy_eval_isaac._install(pes, bridge)
        self.assertEqual(pes.reset_trial_state("env", 1, 2, seed=7), "reset done")
        self.assertEqual(order, [("reset", "env", 7), ("new_trial", None)])
        self.assertEqual(pes.reset_trial_state.__name__, "reset_trial_state")
        self.assertIsNone(pes.ISAAC_TRIAL_TEXTURES)

    def test_each_trial_is_reskinned_with_the_draw_for_its_seed(self):
        order = []
        pes = fake_pes()
        pes.reset_trial_state = lambda env, *args, seed: order.append(("reset", seed))
        bridge = FakeBridge()
        bridge.new_trial = lambda texture_sets=None: order.append(("new_trial", texture_sets))
        draw = lambda seed: {"Chair176": seed % 3 + 1}  # noqa: E731
        policy_eval_isaac._install(pes, bridge, texture_sets=draw)
        pes.reset_trial_state("env", 1, 2, seed=4)
        pes.reset_trial_state("env", 1, 2, seed=5)
        self.assertEqual(order, [("reset", 4), ("new_trial", {"Chair176": 2}),
                                 ("reset", 5), ("new_trial", {"Chair176": 3})])
        self.assertIs(pes.ISAAC_TRIAL_TEXTURES, draw)  # the recorder writes the same draw

    def test_the_draw_follows_the_switch(self):
        textures = {"bhddl.mujoco.scene.textures": types.SimpleNamespace(
            assign=lambda seed, episode=0, counts=None: {"Chair176": seed * 100 + episode})}
        from behavior_humanoid_policy.rollout import textures as rollout_textures

        with mock.patch.dict(sys.modules, textures), \
                mock.patch.object(rollout_textures, "_counts", lambda: {"Chair176": 3}):
            on = policy_eval_isaac.trial_texture_sets(["--seed", "10"], {"BHP_TRIAL_OFFSET": "10"})
            self.assertEqual(on(13), {"Chair176": 13})  # base 0, trial 13
            off = policy_eval_isaac.trial_texture_sets(
                ["--seed=10"], {"BHP_TRIAL_OFFSET": "10", "BHP_TRIAL_TEXTURES": "0"})
            self.assertEqual((off(13), off(19)), ({"Chair176": 1000}, {"Chair176": 1000}))  # assign(10, 0)

    def test_a_settle_that_begins_the_trial_is_not_followed_by_a_second_begin(self):
        order = []
        pes = fake_pes()
        bridge = FakeBridge()
        bridge.new_trial = lambda texture_sets=None: order.append(("new_trial", texture_sets))
        bridge.frames = lambda env: order.append(("frames", env))
        draw = lambda seed: {"Chair176": seed}  # noqa: E731

        def reset_and_settle(env, *args, seed):  # what rollout_settle.bind_settle installs
            order.append(("reset", seed))
            begin, render = pes.SETTLE_RENDER
            begin(seed)
            render(env)

        pes.reset_trial_state = reset_and_settle
        policy_eval_isaac._install(pes, bridge, texture_sets=draw)
        pes.reset_trial_state("env", 1, 2, seed=5)
        self.assertEqual(order, [("reset", 5), ("new_trial", {"Chair176": 5}), ("frames", "env")])
        order.clear()
        pes2 = fake_pes()
        pes2.reset_trial_state = lambda env, *a, seed: order.append(("reset", seed))
        policy_eval_isaac._install(pes2, bridge, texture_sets=draw)
        pes2.reset_trial_state("env", 1, 2, seed=6)
        self.assertEqual(order, [("reset", 6), ("new_trial", {"Chair176": 6})])

    def test_the_reset_carries_the_sets_and_boot_the_first_trials(self):
        bridge, sent = self.bridge()
        headers = []
        call = bridge._call
        bridge._call = lambda header, timeout: (headers.append(header), call(header, timeout))[1]
        bridge.new_trial({"Chair176": 2})
        self.assertEqual(headers[-1], {"op": "reset", "texture_sets": {"Chair176": 2}})
        bridge.new_trial()
        self.assertEqual(headers[-1], {"op": "reset", "texture_sets": None})
        # Before boot the sets wait for the boot header.
        bridge._booted = False
        bridge.new_trial({"Table295": 3})
        self.assertEqual(bridge._texture_sets, {"Table295": 3})
        self.assertEqual(len(headers), 2)


class RecordedCameraTest(unittest.TestCase):
    """The rollout renders at the size the data recorded for its training frames."""

    def setUp(self):
        import json
        import tempfile

        self.json = json
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def dataset(self, name: str, **manifest) -> Path:
        path = self.root / "data" / name
        path.mkdir(parents=True)
        (path / "conversion_manifest.json").write_text(self.json.dumps(manifest))
        return path

    def checkpoint(self, dataset: Path) -> Path:
        run = self.root / "runs" / f"run_{dataset.name}"
        (run / "train").mkdir(parents=True)
        (run / "train" / "status.json").write_text(self.json.dumps({"dataset_dir": str(dataset)}))
        checkpoint = run / "train/checkpoints/025000/pretrained_model"
        checkpoint.mkdir(parents=True)
        return checkpoint

    def test_no_camera_metadata_does_not_select_teleoperation(self):
        dataset = self.dataset("derived", input=str(self.root / "pure"))
        checkpoint = self.checkpoint(dataset)
        self.assertIsNone(policy_eval_isaac.training_render_bounces(checkpoint)[0])
        self.assertEqual(policy_eval_isaac.training_ego_resolution(checkpoint)[0],
                         policy_eval_isaac.REPLAY_EGO_RES)

    def test_the_conversion_record_sets_the_ego_size(self):
        cameras = {"observation.images.left": [640, 480]}
        ckpt = self.checkpoint(self.dataset("stereo", ego_from_replay=True, source_cameras=cameras))
        size, why = policy_eval_isaac.training_ego_resolution(ckpt)
        self.assertEqual(size, (640, 480))
        self.assertIn("recorded by the conversion", why)

    def test_a_pulled_checkpoint_reads_its_run_json(self):
        # On the rollout machine the dataset is elsewhere; run.json travelled with the checkpoints.
        run = self.root / "pulled" / "make_coffee__ego__gr00t__x"
        checkpoint = run / "checkpoints" / "88k"
        checkpoint.mkdir(parents=True)
        (run / "run.json").write_text(self.json.dumps({"dataset": {"source_cameras": {
            "observation.images.left": [640, 480], "observation.images.wrist_left": [320, 240]}}}))
        self.assertEqual(policy_eval_isaac.training_ego_resolution(checkpoint)[0], (640, 480))
        self.assertEqual(policy_eval_isaac.ego_resolution(True, checkpoint)[0], (640, 480))
        self.assertEqual(policy_eval_isaac.training_wrist_resolution(checkpoint)[0], (320, 240))
        # Nothing recorded: what every earlier dataset was rendered at.
        (run / "run.json").write_text(self.json.dumps({"dataset": {}}))
        self.assertEqual(policy_eval_isaac.training_ego_resolution(checkpoint)[0], (424, 240))
        self.assertEqual(policy_eval_isaac.training_wrist_resolution(checkpoint)[0], policy_eval_isaac.WRIST_RES)

    def test_main_renders_at_the_recorded_size_with_the_scene_cameras(self):
        scene = '<mujoco><camera name="zed_camera_left" fovy="60"/></mujoco>'
        env = types.SimpleNamespace(scene_xml_text=scene, data=types.SimpleNamespace(time=0),
                                    get_rest_poses=dict, get_robot_link_poses=dict, get_obj_states=dict)
        pes = fake_pes()
        simulator = types.ModuleType("behavior_humanoid")
        simulator.rollout = types.ModuleType("behavior_humanoid.rollout")
        simulator.rollout.policy_eval_sync = pes
        modules = {"behavior_humanoid": simulator, "behavior_humanoid.rollout": simulator.rollout,
                   "behavior_humanoid.rollout.policy_eval_sync": pes}

        def evaluate(argv):
            self.assertEqual(pes.render_left_policy_image(env).shape, (224, 224, 3))
            return 0

        pes.main = evaluate
        for width, height in ((424, 240), (640, 480)):
            size = [width, height]
            cameras = {"observation.images.left": size}
            checkpoint = self.checkpoint(self.dataset(str(width), ego_from_replay=True, source_cameras=cameras))
            stereo = np.zeros((height, 2 * width, 3), dtype=np.uint8)
            replies = [({}, b""), ({"stereo_shape": stereo.shape}, stereo.tobytes())]
            with (self.subTest(size=size), mock.patch.dict(sys.modules, modules),
                  mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(sys, "path", sys.path.copy()),
                  mock.patch.object(policy_eval_isaac, "_BRIDGE", None),
                  mock.patch.object(policy_eval_isaac.IsaacBridge, "start"),
                  mock.patch.object(policy_eval_isaac.IsaacBridge, "_call", side_effect=replies) as call):
                result = policy_eval_isaac.main(["--isaac-python", sys.executable, "--bh-repo-root", str(self.root),
                                                "--checkpoint", str(checkpoint), "--no-video"])
                self.assertEqual(result, 0)
                boot = call.call_args_list[0].args[0]
                self.assertEqual(boot["res"], size)
                self.assertEqual(boot["scene_xml"], scene)
                self.assertEqual(pes.ISAAC_EGO_RENDER, {"res": size, "fovy": {}})
