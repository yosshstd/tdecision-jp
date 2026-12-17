import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import dataset
import edit
import jp
from native import Head, LIB, WIDTH


class FitTests(unittest.TestCase):
    def test_groups(self):
        records = [{'group_id': str(i // 3)} for i in range(900)]
        split = dataset.partitions(records)
        self.assertEqual(sorted(np.concatenate(split).tolist()), list(range(900)))
        groups = [{records[i]['group_id'] for i in idx} for idx in split]
        self.assertEqual(sum(map(len, groups)), 300)
        rev = dataset.partitions(records[::-1])
        self.assertEqual(groups, [{records[::-1][i]['group_id'] for i in idx} for idx in rev])

    def test_labels(self):
        r = dict(id='x', labels=['true', 'false'], teacher_probs=[.6, .4],
                 input=dict(options=[dict(label='false'), dict(label='true')]))
        np.testing.assert_allclose(dataset.ordered(r, 'teacher_probs'), [.4, .6])
        r['teacher_probs'] = [float('nan'), 1.]
        with self.assertRaises(ValueError):
            dataset.ordered(r, 'teacher_probs')

    def test_mask(self):
        z = np.array([[0., -1., 9999.], [-2., 1., 2.]])
        k = np.array(['noul', 'score'])
        p = np.array([[1., 0., 0.], [0., 0., 1.]])
        self.assertEqual(edit.top(z, k).tolist(), [0, 2])
        self.assertTrue(np.isfinite(edit.metrics(z, k, p)['all']['kl']))

    def test_selection(self):
        rng = np.random.default_rng(9)
        h = rng.normal(size=(900, 12))
        k = np.array(['noul', 'score', 'choice'] * 300)
        z = rng.normal(size=(900, 3))
        train, valid = np.arange(600), np.arange(600, 750)
        def probabilities(x):
            p = np.exp(edit.masked(x, k))
            return p / p.sum(1, keepdims=True)
        def choose(p):
            return edit.search(h, z, k, p, train, valid, lambda d: (d, d))[0]
        self.assertIsNone(choose(probabilities(z)))
        target = probabilities(z + h[:, :1] * np.array([-1., 1., 0.]))
        info, delta = choose(target)
        self.assertLess(info['validation_estimate']['all']['kl'], .01)
        np.testing.assert_allclose(delta.sum(0), 0., atol=1e-10)
        target[750:] = 0  # held-out responses cannot influence selection
        np.testing.assert_array_equal(choose(target)[1], delta)
        for mode, _, candidate in edit.directions(h, z, k, probabilities(z)):
            if mode == 'binary':
                self.assertFalse(candidate[2].any())

    def test_guards(self):
        base = {key: dict(agree=5, kl=.1) for key in (*dataset.KINDS, 'all')}
        new = dict(base, all=dict(agree=6, kl=.09))
        self.assertTrue(edit.acceptable(base, new))
        self.assertFalse(edit.acceptable(base, dict(new, score=dict(agree=4))))
        self.assertFalse(edit.acceptable(base, dict(new, all=dict(agree=6, kl=.11))))
        with self.assertRaises(ValueError):
            jp.verify_readout(np.eye(3), np.zeros((3, 3)), np.eye(3))

    def test_pipeline_reloads_and_rejects_regression(self):
        import contextlib
        import io
        import json
        from types import SimpleNamespace
        rng = np.random.default_rng(2026)
        hidden = rng.normal(size=(1500, 8)).astype(np.float32)
        weights = np.eye(3, 8, dtype=np.float32)
        kinds = np.array(list(dataset.KINDS) * 500)
        desired = weights.copy()
        desired[:, 3] = [-.19, .19, 0]
        soft = np.exp(edit.masked(hidden @ desired.T, kinds))
        soft /= soft.sum(1, keepdims=True)
        rows = [dict(input=i, group_id=str(i)) for i in range(len(kinds))]
        encoder = SimpleNamespace(codes=np.arange(3), encode=lambda i, verify: np.array([i]))
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            src = Path(directory) / 'base'
            with src.open('wb') as f:
                np.save(f, weights)
            args = SimpleNamespace(teacher=None, reference=None, model=src, ctx=10, layers=0,
                                   assets=None, audit=False, smoke=False, fit_size=512)
            class MockHead:
                def __init__(self, path, codes):
                    self.raw = self.w = np.load(path)
                    self.dtype = 0

                def calibrated(self, delta, features):
                    return delta, self.w + delta

                def export(self, file, raw):
                    with file.open('xb') as out:
                        np.save(out, raw)

            def evaluate(path, args, tokens, codes, idx, cache=None):
                w = np.load(path)
                if reject and path != src:
                    w = weights
                return hidden[idx], hidden[idx] @ w.T

            stack.enter_context(patch('jp.data.load_teacher', return_value=rows))
            stack.enter_context(patch('jp.data.arrays', return_value=(kinds, soft, soft.argmax(1))))
            stack.enter_context(patch('jp.data.Encoder', return_value=encoder))
            stack.enter_context(patch.multiple(jp, WIDTH=8, Head=MockHead, gather=evaluate))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            for reject in [False, True]:
                args.out = Path(directory) / str(reject)
                jp.experiment(args)
                report = json.loads((args.out / 'report.json').read_text())
                self.assertEqual(len(report['candidates']), 27)
                self.assertIn('reloaded_validation', report)
                self.assertEqual(report['status'], 'keep_original' if reject else 'edited')
                self.assertEqual((args.out / 'T-Decision-JP-Q4_K_M.gguf').exists(), not reject)
                if not reject:
                    self.assertGreater(report['fixed'], report['regressed'])
            np.testing.assert_array_equal(np.load(src), weights)

    def test_cache(self):
        from types import SimpleNamespace
        calls = []
        def run(x):
            calls.append(1)
            return np.full(WIDTH, x), np.full(3, x)
        with tempfile.TemporaryDirectory() as directory, patch('jp.Engine') as engine:
            engine.return_value.__enter__.return_value = run
            args = ('fake', SimpleNamespace(layers=0, ctx=32), range(130), None,
                    np.arange(130), Path(directory))
            first = jp.gather(*args)
            (Path(directory) / '128.npy').unlink()
            second = jp.gather(*args)
            self.assertEqual(len(calls), 132)
            for a, b in zip(first, second):
                np.testing.assert_array_equal(a, b)


# Real ggml Q6_K round-trip on a sparse, single-tensor GGUF fixture.
LIBRARY = Path(os.getenv('JP_TEST_LIB', LIB))


@unittest.skipUnless(LIBRARY.exists(), 'build native library for GGUF tests')
class NativeTests(unittest.TestCase):
    def test_q6_round_trip(self):
        name = b'output.weight'
        header = struct.pack('<4sIQQQ', b'GGUF', 3, 1, 0, len(name)) + name
        header += struct.pack('<IQQIQ', 2, WIDTH, 248320, 14, 0)
        header += b'\0' * (-len(header) % 32)
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / 'source.gguf'
            with src.open('wb') as f:
                f.write(header)
                f.truncate(len(header) + 248320 * 2100)
            codes = [3, 7, 12]
            head = Head(src, codes, LIBRARY)
            self.assertEqual(head.offsets[0], len(header) + 3 * 2100)
            delta = np.random.default_rng(6).normal(0, .02, (3, WIDTH))
            delta[2] = 0
            actual, raw = head.project(delta)
            self.assertLess(np.linalg.norm(actual-delta) / np.linalg.norm(delta), .05)
            np.testing.assert_array_equal(raw[2], head.raw[2])
            features = np.random.default_rng(9).normal(size=(65, WIDTH))
            initial = np.linalg.norm(features @ (actual - delta).T)
            actual, raw = head.calibrated(delta, features)
            self.assertLessEqual(np.linalg.norm(features @ (actual-delta).T), initial + 1e-6)
            # Test the production writer with a short copy, then restore sparse length.
            size = src.stat().st_size
            with src.open('r+b') as f:
                f.truncate(head.offsets[-1] + head.size)
            before = src.read_bytes()
            dest = src.with_name('copy.gguf')
            head.export(dest, raw)
            with self.assertRaises(FileExistsError):
                head.export(src, raw)
            self.assertEqual(src.read_bytes(), before)
            with dest.open('r+b') as f:
                f.truncate(size)
            check = Head(dest, codes, LIBRARY)
            np.testing.assert_array_equal(check.w, actual)
            self.assertFalse(Head(dest, [1, 4, 11], LIBRARY).raw.any())


if __name__ == '__main__':
    unittest.main()
