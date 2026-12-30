import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.language.stage_language import catalog_instructions
from behavior_humanoid_policy.policy.pi05.prepare_base import TOKEN_HEADROOM, measure_prompt_tokens


class PromptLengthsTest(unittest.TestCase):
    def test_bake_checks_every_rendering_and_keeps_per_task_maxima(self):
        seen = set()

        def tokenize(prompt):
            seen.add(prompt)
            return {"input_ids": prompt.encode()}

        tokenizer = SimpleNamespace(from_pretrained=lambda repo: tokenize)
        expected = {
            f"Task: {text}, State: {state};\nAction: "
            for text, _ in catalog_instructions()
            for state in ("255 255", "-1 -1")
        }
        limit = max(len(prompt.encode()) for prompt in expected) + TOKEN_HEADROOM
        with patch.dict(sys.modules, transformers=SimpleNamespace(AutoTokenizer=tokenizer)):
            measured = measure_prompt_tokens(2, limit)
            self.assertEqual(seen, expected)
            self.assertEqual(len(measured), 2 * len({task for _, task in catalog_instructions()}))
            self.assertEqual(max(measured.values()), limit - TOKEN_HEADROOM)
            with self.assertRaisesRegex(ValueError, "tokenizer_max_length"):
                measure_prompt_tokens(2, limit - 1)
