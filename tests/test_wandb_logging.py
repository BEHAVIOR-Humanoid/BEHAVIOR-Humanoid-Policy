import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.training.wandb_logging import logging_env  # noqa: E402


class WandbLoggingTest(unittest.TestCase):
    def setUp(self):
        self.tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_credentials_are_loaded_only_into_child_environment(self):
        path = self.tmp_path / 'wandb.json'
        path.write_text(json.dumps({'api_key': 'test-key'}))
        path.chmod(0o600)
        original = {'BHP_WANDB_CREDENTIAL_FILE': str(path), 'WANDB_ENTITY': 'shared-team',
                    'WANDB_LOG_MODEL': 'checkpoint'}
        result = logging_env(original)
        self.assertEqual(result['WANDB_API_KEY'], 'test-key')
        self.assertEqual(result['WANDB_ENTITY'], 'shared-team')
        self.assertEqual(result['WANDB_LOG_MODEL'], 'false')
        self.assertNotIn('WANDB_API_KEY', original)

    def test_public_credentials_are_rejected(self):
        for mode in (0o644, 0o640, 0o666):
            with self.subTest(mode=oct(mode)):
                path = self.tmp_path / f'wandb-{mode:o}.json'
                path.write_text('{"api_key":"test-key"}')
                path.chmod(mode)
                with self.assertRaisesRegex(ValueError, 'private'):
                    logging_env({'BHP_WANDB_CREDENTIAL_FILE': str(path)})

    def test_malformed_secret_is_not_in_error(self):
        path = self.tmp_path / 'wandb.json'
        path.write_text('secret-invalid-json')
        path.chmod(0o600)
        with self.assertRaises(ValueError) as error:
            logging_env({'BHP_WANDB_CREDENTIAL_FILE': str(path)})
        self.assertNotIn('secret-invalid-json', str(error.exception))


if __name__ == '__main__':
    unittest.main()
