from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))
from v3_fixture import write_v3
from object_fixture import rendered_instruction
from behavior_humanoid_policy.policy.psi0 import convert as convert_psi0
from behavior_humanoid_policy.policy.gr00t import convert as convert_gr00t
from behavior_humanoid_policy.language.stage_language import (
    DEFAULT_CATALOG_ROOT, StageLanguageError, dataset_language, load_catalog,
)


class VlaConversionLanguageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.v3 = self.root / 'v3'
        self.out = self.root / 'converted'

    def labels(self, out, eid=0):
        table = pq.read_table(out / 'data/chunk-000' / f'episode_{eid:06d}.parquet')
        tasks = [json.loads(line)['task'] for line in (out / 'meta/tasks.jsonl').read_text().splitlines()]
        self.assertNotIn('substage_index', table.column_names)
        return table, [tasks[idx] for idx in table['task_index'].to_pylist()]

    def test_both_converters_keep_full_instructions_and_preserve_actions(self):
        task = 'checkout_grocery_at_checkout_counter'
        write_v3(self.v3, task, [range(7)], frame_skip=2)
        source = pq.read_table(self.v3 / "data/chunk-000/file-000.parquet")
        expected = np.array(source["action"].to_pylist())
        instruction = rendered_instruction(task)
        for policy, converter in (("gr00t", convert_gr00t), ("psi0", convert_psi0)):
            with self.subTest(policy=policy):
                out = self.root / policy
                converter.convert_session(self.v3, out)
                table, texts = self.labels(out)
                self.assertEqual(texts, [instruction] * 7)
                self.assertEqual(table['task_index'].to_pylist(), [0] * 7)
                action = np.asarray(table['action'].to_pylist())
                if converter is convert_psi0:
                    action = np.concatenate([np.asarray(table[k].to_pylist())
                                             for k in ('action.body_token', 'action', 'action.neck')], axis=1)
                np.testing.assert_array_equal(action, expected)
                manifest = json.loads((out / 'conversion_manifest.json').read_text())
                self.assertNotIn('language_catalogs', manifest)
                self.assertEqual(manifest["language"], {task: {
                    "instruction": load_catalog(DEFAULT_CATALOG_ROOT, task)["instruction"], "task_indices": [0]}})
                episodes = [json.loads(line) for line in (out / 'meta/episodes.jsonl').read_text().splitlines()]
                self.assertEqual(episodes[0]['tasks'], [instruction])
                self.assertEqual(dataset_language(out)['tasks'], [instruction])
        modality = json.loads((self.root / 'gr00t/meta/modality.json').read_text())
        self.assertEqual(modality['annotation'], {'human.task_description': {'original_key': 'task_index'}})

    def test_train_val_share_one_table_and_have_split_local_provenance(self):
        task = 'cut_vegetables'
        assets = [{'vegetable': 'onion'}, {'vegetable': 'cucumber'}]
        write_v3(self.v3, task, [range(3), range(7)], assets=assets)
        convert_psi0.convert_session(self.v3, self.out, val_fraction=0.5)
        val = self.out.with_name(self.out.name + '_val')
        expected = [rendered_instruction(task, a) for a in assets]
        self.assertEqual((self.out / 'meta/tasks.jsonl').read_bytes(), (val / 'meta/tasks.jsonl').read_bytes())
        for i, (out, rows) in enumerate(((self.out, 3), (val, 7))):
            manifest = json.loads((out / 'conversion_manifest.json').read_text())
            self.assertEqual(manifest['total_frames'], rows)
            self.assertEqual(len(manifest['episodes']), 1)
            self.assertEqual(manifest['episodes'][0]['task_index'], i)
            self.assertEqual(self.labels(out)[1], [expected[i]] * rows)
            self.assertEqual(dataset_language(out)['tasks'], expected)

    def test_unknown_instruction_is_refused_before_publishing(self):
        write_v3(self.v3, 'clean_up_desktop', [range(5)], instruction='clean up desktop')
        for converter in (convert_gr00t, convert_psi0):
            with self.assertRaises(StageLanguageError):
                converter.convert_session(self.v3, self.out)
            self.assertFalse(self.out.exists())

    def test_split_metadata_failure_cannot_leave_completed_train_output(self):
        write_v3(self.v3, 'checkout_grocery_at_checkout_counter', [range(4)] * 2)
        original = convert_psi0.publish_language

        def fail_val(source, manifest):
            if manifest['split'] == 'val':
                raise OSError('injected metadata failure')
            return original(source, manifest)

        with patch.object(convert_psi0, 'publish_language', fail_val):
            with self.assertRaisesRegex(OSError, 'injected'):
                convert_psi0.convert_session(self.v3, self.out, val_fraction=0.5)
        self.assertFalse(self.out.exists())
        self.assertFalse(self.out.with_name(self.out.name + '_val').exists())

    def test_an_edited_table_is_refused_for_training(self):
        write_v3(self.v3, 'checkout_grocery_at_checkout_counter', [range(4)])
        convert_gr00t.convert_session(self.v3, self.out)
        (self.out / 'meta/tasks.jsonl').write_text('{"task_index":0,"task":"whole task"}\n')
        with self.assertRaises(StageLanguageError):
            dataset_language(self.out)
