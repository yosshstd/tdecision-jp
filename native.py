"""Thin bindings. The source GGUF is always opened read-only."""
import ctypes as ct
import os
import shutil
from pathlib import Path

import numpy as np

from dataset import require

WIDTH = 2560
LIB = Path(__file__).resolve().parent / 'build' / 'libjp.so'
ptr = ct.c_void_p
integer = ct.c_int


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, result
    return fn


class Engine:
    def __init__(self, path, layers, ctx, codes):
        lib = ct.CDLL(str(LIB))
        self.codes = np.ascontiguousarray(codes, dtype=np.int32)
        require(self.codes.shape == (3,), 'need three code tokens')
        self.handle = ptr()
        self.error = bind(lib, 'jp_error', ct.c_char_p)
        self.close = bind(lib, 'jp_close', None, ptr)
        self.run = bind(lib, 'jp_forward', integer, ptr, ptr, integer, ptr, ptr, ptr)
        start = bind(lib, 'jp_open', integer, ct.c_char_p, integer, integer, ct.POINTER(ptr))
        self.check(start(os.fsencode(path), layers, ctx, ct.byref(self.handle)))

    def check(self, status):
        if status:
            raise RuntimeError(self.error().decode(errors='replace'))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close(self.handle)
        self.handle = None

    def __call__(self, ids):
        h, z = np.empty(WIDTH, np.float32), np.empty(3, np.float32)
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        require(ids.ndim == 1 and self.handle, 'bad input/session')
        self.check(self.run(self.handle, ids.ctypes.data, len(ids), self.codes.ctypes.data,
                            h.ctypes.data, z.ctypes.data))
        require(np.isfinite(h).all() and np.isfinite(z).all() and np.any(h), 'invalid model output')
        return h, z


class Head:
    def __init__(self, path, codes, library=LIB):
        lib = ct.CDLL(str(library))
        layout = bind(lib, 'jp_layout', integer, ct.c_char_p, ptr)
        self.codec = bind(lib, 'jp_codec', integer, integer, integer, ptr, ptr)
        self.path = Path(path)
        require(len(set(codes)) == 3 and min(codes) >= 0 and max(codes) < 248320, 'invalid code IDs')
        info = np.empty(3, np.int64)
        status = layout(os.fsencode(path), info.ctypes.data)
        require(not status, f'unsupported GGUF output.weight ({status}), use full T-Decision 4B Q4_K_M')
        start, self.size, self.dtype = map(int, info)
        require(0 < start and start + self.size * 248320 <= self.path.stat().st_size,
                'truncated output.weight')
        self.offsets = [start + int(i) * self.size for i in codes]
        self.raw = np.empty((3, self.size), np.uint8)
        self.w = np.empty((3, WIDTH), np.float32)
        with self.path.open('rb') as f:
            for i, offset in enumerate(self.offsets):
                f.seek(offset)
                require(f.readinto(self.raw[i]) == self.size, 'missing row')
                self.convert(False, self.raw[i], self.w[i])
        require(np.isfinite(self.w).all(), 'bad head values')

    def convert(self, encode, raw, row):
        require(self.codec(self.dtype, int(encode), raw.ctypes.data, row.ctypes.data) == 0,
                'ggml row conversion failed')

    def project(self, delta):
        """Return exact decoded change and replacement bytes, preserving untouched rows."""
        require(delta.shape == self.w.shape and np.isfinite(delta).all(), 'invalid correction')
        w = np.array(self.w + delta, dtype=np.float32, order='C')
        raw = self.raw.copy()
        for i in range(3):
            if np.any(delta[i]):
                self.convert(True, raw[i], w[i])
        require(np.isfinite(w).all(), 'invalid quantization')
        return w - self.w, raw

    def export(self, target, raw):
        require(raw.shape == self.raw.shape and raw.dtype == np.uint8, 'invalid patch')
        with self.path.open('rb') as src, Path(target).open('xb') as dest:
            shutil.copyfileobj(src, dest, 8 * 1024**2)
            for i, offset in enumerate(self.offsets):
                dest.seek(offset)
                dest.write(raw[i].tobytes())

    def calibrated(self, delta, features):
        """Minimize quantization error in logit space, not just in weight space.

        K-quants store independent 256-value blocks. Pick the original block or
        one of three legal ggml encodings. The unmodified projection is the
        initial point, so each coordinate step can only reduce calibration SSE.
        """
        if self.dtype not in (12, 13, 14):  # Q4_K, Q5_K, Q6_K
            return self.project(delta)
        change, raw = self.project(delta)
        candidates = [(np.zeros_like(change), self.raw), self.project(.65*delta),
                      self.project(1.35*delta)]
        err = features @ (change - delta).T
        stride = self.size // (WIDTH // 256)
        for j in range(WIDTH // 256):
            cols = slice(j * 256, (j+1) * 256)
            block = slice(j * stride, (j+1) * stride)
            start = change[:, cols].copy()
            initial_error = err.copy()
            for other, packed in candidates:
                trial = initial_error + features[:, cols] @ (other[:, cols] - start).T
                take = (trial**2).sum(0) < (err**2).sum(0)
                err[:, take] = trial[:, take]
                change[take, cols] = other[take, cols]
                raw[take, block] = packed[take, block]
        return change, raw
