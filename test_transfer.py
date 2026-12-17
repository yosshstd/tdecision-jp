from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import json

import numpy as np

import transfer


class TransferTest(unittest.TestCase):
    def test_single_pass(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)
            base = run / 'base'
            edited = run / 'jp'
            base.write_bytes(b'base')
            edited.write_bytes(b'edited')
            report = dict(source_sha256=transfer.sha(base), edited_sha256=transfer.sha(edited),
                          cache_key='a'*64, centered_logit_rmse=0, head_type=14,
                          code_ids=[32, 33, 34], sizes=dict(fit=8002, validation=998, test=1000))
            (run/'report.json').write_text(json.dumps(report))
            w = np.eye(3, 2560, dtype=np.float32)
            def head(path, codes):
                return SimpleNamespace(w=w if path == base else 2*w,
                                       dtype=14, offsets=[1,2,3], raw=np.zeros((3,2100),np.uint8))
            h = np.ones((7, 2560),np.float32)
            z = h @ w.T
            with patch('transfer.Head', head), patch('transfer.features', return_value=(h,z)):
                transfer.export(run, base, edited)
            with np.load(run/'readout.npz', allow_pickle=False) as f:
                np.testing.assert_array_equal(f['h'], h)
            with self.assertRaises(ValueError):
                transfer.ScoreOnly(run/'score-only.npz', edited)
            router = transfer.ScoreOnly(run/'score-only.npz', base)
            for count in range(2, 11):
                original = np.arange(count, dtype=np.float32)
                for task in ('choice', 'noul'):
                    self.assertIs(router.apply(task, None, original), original)
                expected = original.copy()
                expected[:3] += 1
                np.testing.assert_array_equal(router.apply('score',h[0],original),expected)
                np.testing.assert_array_equal(original,np.arange(count))

    def test_mismatched_cache(self):
        with self.assertRaises(ValueError):
            transfer.features(Path('.'), '../')
