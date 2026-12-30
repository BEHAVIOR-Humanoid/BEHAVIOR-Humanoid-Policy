"""The physics solver a rollout ran with (BH_PHYSICS_SOLVER) takes part in the resume check."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from behavior_humanoid_policy.checkpoint import run_layout
from behavior_humanoid_policy.rollout import recording as rr  # noqa: E402


def write(root: Path, name: str, environment: dict) -> None:
    path = root / rr.TRIALS_DIR / name / rr.TRIAL_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"provenance": {"environment": environment, "settle_ticks": 100}}))


class SolverTest(unittest.TestCase):
    def test_unset_is_the_robot_xmls_pgs(self):
        self.assertEqual(run_layout.physics_solver(None), "pgs")
        self.assertEqual(run_layout.physics_solver({}), "pgs")
        self.assertEqual(run_layout.physics_solver({"BH_PHYSICS_SOLVER": " Newton "}), "newton")

    def test_resume_refuses_another_solver(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "trial_0000", {})  # before 2026-11-22: PGS
            with self.assertRaisesRegex(ValueError, "physics solver pgs.*BH_PHYSICS_SOLVER=pgs"):
                run_layout.check_dynamics(run_layout.read_trials(root), 100, 0, {"BH_PHYSICS_SOLVER": "newton"})
            run_layout.check_dynamics(run_layout.read_trials(root), 100, 0, {"BH_PHYSICS_SOLVER": "pgs"})
            run_layout.check_dynamics(run_layout.read_trials(root), 100, 0, {})

    def test_resume_of_a_newton_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "trial_0000", {"BH_PHYSICS_SOLVER": "newton"})
            run_layout.check_dynamics(run_layout.read_trials(root), 100, 0, {"BH_PHYSICS_SOLVER": "newton"})
            with self.assertRaises(ValueError):
                run_layout.check_dynamics(run_layout.read_trials(root), 100, 0, {})

    def test_a_kept_trial_must_share_the_solver(self):
        with tempfile.TemporaryDirectory() as tmp:
            trial_dir = Path(tmp) / "trial_0000"
            trial_dir.mkdir()
            (trial_dir / rr.ROLLOUT_FILE).write_bytes(b"")
            provenance = {key: None for key in rr.SAME_TRIAL}
            (trial_dir / rr.TRIAL_FILE).write_text(json.dumps({
                "result": {"termination_reason": "max_ticks"}, "error": None, "recording": {},
                "provenance": {**provenance, "environment": {}}}))
            with self.assertRaisesRegex(ValueError, "physics solver"):
                rr._finished(trial_dir, {**provenance, "environment": {"BH_PHYSICS_SOLVER": "newton"}})
            kept = rr._finished(trial_dir, {**provenance, "environment": {"BH_PHYSICS_SOLVER": "pgs"}})
            self.assertEqual(kept["termination_reason"], "max_ticks")


class SettleRenderTest(unittest.TestCase):
    """settle_render_ticks: absent in records from before 2026-11-22, which means 0."""

    def test_the_module_value(self):
        import types

        self.assertEqual(rr._module_settle_render_ticks(types.SimpleNamespace(SETTLE_TICKS=100, SETTLE_RENDER_TICKS=20)), 0)
        isaac = types.SimpleNamespace(SETTLE_RENDER=(None, None), SETTLE_TICKS=100, SETTLE_RENDER_TICKS=20)
        self.assertEqual(rr._module_settle_render_ticks(isaac), 20)
        isaac.SETTLE_TICKS = 5
        self.assertEqual(rr._module_settle_render_ticks(isaac), 5)  # cannot draw more than it settles

    def test_old_records_resume_where_nothing_is_rendered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "trial_0000", {})  # no settle_render_ticks
            run_layout.check_dynamics(run_layout.read_trials(root), 100, 0, {})
            with self.assertRaisesRegex(ValueError, "settle_render_ticks=0.*renders 20"):
                run_layout.check_dynamics(run_layout.read_trials(root), 100, 20, {})

    def test_a_kept_trial_must_share_the_settle_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            trial_dir = Path(tmp) / "trial_0000"
            trial_dir.mkdir()
            (trial_dir / rr.ROLLOUT_FILE).write_bytes(b"")
            provenance = {key: None for key in rr.SAME_TRIAL}
            (trial_dir / rr.TRIAL_FILE).write_text(json.dumps({
                "result": {"termination_reason": "max_ticks"}, "error": None, "recording": {},
                "provenance": {**provenance, "environment": {}}}))  # an old record: neither field
            kept = rr._finished(trial_dir, {**provenance, "environment": {}, "settle_render_ticks": 0})
            self.assertEqual(kept["termination_reason"], "max_ticks")
            with self.assertRaisesRegex(ValueError, "settle_render_ticks"):
                rr._finished(trial_dir, {**provenance, "environment": {}, "settle_render_ticks": 20})


if __name__ == "__main__":
    unittest.main()
