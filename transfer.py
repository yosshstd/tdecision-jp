"""Export a portable readout cache and a Score-only inference sidecar.

Run in the checkout that produced the first full experiment:
    .venv/bin/python transfer.py --run run --model /path/to/original.gguf

No network access or model inference. Never commit the generated private files.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from dataset import require
from jp import sha, verify_readout
from native import Head, WIDTH


def features(run, key):
    require(re.fullmatch('[a-f0-9]{64}', key), 'invalid cache key')
    matrix = np.empty((10000, WIDTH + 3), dtype=np.float32)
    for start in range(0, len(matrix), 128):
        path = run / 'features' / key / f'{start}.npy'
        a = np.load(path, allow_pickle=False)
        batch = matrix[start:start+128]
        require(a.dtype == np.float32 and a.shape == batch.shape and np.isfinite(a).all(),
                f'bad feature chunk: {path.name}')
        batch[:] = a
    return matrix[:, :WIDTH], matrix[:, WIDTH:]


def save(path, **values):
    with path.open('xb') as out:
        np.savez_compressed(out, **values)
    print(path, path.stat().st_size, 'bytes')


def export(run, model, edited=None):
    report = json.loads((run / 'report.json').read_text(encoding='utf8'))
    require(report['sizes'] == dict(fit=8002, validation=998, test=1000),
            'need a full 10k run, not a subsample')
    codes = report['code_ids']
    require(codes == [32, 33, 34] and report['head_type'] == 14, 'expected A/B/C and Q6_K')
    source = report['source_sha256']
    require(sha(model) == source, 'pass the original model used by this run')
    base = Head(model, codes)
    h, z = features(run, report['cache_key'])
    rmse = verify_readout(h, z, base.w)
    require(abs(rmse - report['centered_logit_rmse']) < 1e-4, 'cache/report mismatch')
    data = dict(source=source, codes=codes, raw=base.raw, weights=base.w, h=h, logits=z,
                offsets=base.offsets, head_type=base.dtype, cache_key=report['cache_key'])
    edited = edited or run / 'T-Decision-JP-Q4_K_M.gguf'
    if edited.exists() and report.get('edited_sha256'):
        require(sha(edited) == report['edited_sha256'], 'wrong edited GGUF')
        new = Head(edited, codes)
        require(new.dtype == base.dtype and new.offsets == base.offsets, 'incompatible edited head')
        data.update(edited_raw=new.raw, edited_weights=new.w)
    save(run / 'readout.npz', **data)
    if 'edited_weights' in data:
        save(run / 'score-only.npz', source=source, codes=codes, delta=new.w-base.w)


class ScoreOnly:
    """Apply after the original forward pass, before normalizing candidate logits.

    Inputs: one final normalized hidden vector and one vector of raw candidate
    logits in New256 order (A, B, C, ...). Never pass a vector of probabilities.
    """
    def __init__(self, path, original):
        with np.load(path, allow_pickle=False) as f:
            require(str(f['source']) == sha(original), 'sidecar requires the original GGUF')
            require(f['codes'].tolist() == [32, 33, 34], 'unexpected code order')
            self.delta = f['delta']
        require(self.delta.shape == (3, WIDTH) and np.isfinite(self.delta).all(), 'bad sidecar')

    def apply(self, kind, h, logits):
        if kind != 'score':
            return logits
        z = np.asarray(logits)
        require(z.ndim == 1 and z.size >= 2 and z.dtype.kind == 'f', 'need float logits')
        require(np.shape(h) == (WIDTH,), 'expected one normalized hidden vector')
        out = z.copy()
        n = min(3, len(out))
        out[:n] += self.delta[:n] @ h
        return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=Path('run'))
    p.add_argument('--model', type=Path, required=True, help='original T-Decision Q4_K_M')
    p.add_argument('--edited', type=Path, help='optional path if the edited GGUF was moved')
    args = p.parse_args()
    export(args.run, args.model, args.edited)
