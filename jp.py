"""Fit a small, quantization-aware readout edit on Gemini 2 distributions."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

import dataset as data
from dataset import require
from edit import acceptable, metrics, search, top
from native import Engine, Head, WIDTH


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_report(path, report):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def show(label, result):
    print(label, ' '.join(f"{k}={v['correct']}/{v['n']} ({v['accuracy']:.2%})"
                          for k, v in result.items()), flush=True)


def gather(model, args, tokens, codes, indices, cache=None):
    """Fixed-width checkpoints. A crash can lose at most one chunk."""
    h = np.empty((len(indices), WIDTH), np.float32)
    z = np.empty((len(indices), 3), np.float32)
    from contextlib import ExitStack
    with ExitStack() as stack:
        engine = None
        for start in range(0, len(indices), 128):
            end = min(start + 128, len(indices))
            dest = cache / f'{start}.npy' if cache else None
            if dest and dest.exists():
                part = np.load(dest, allow_pickle=False)
                require(part.shape == (end-start, WIDTH+3) and np.isfinite(part).all(),
                        f'bad cache: {dest}')
                h[start:end], z[start:end] = part[:, :WIDTH], part[:, WIDTH:]
            else:
                if engine is None:
                    engine = stack.enter_context(Engine(model, args.layers, args.ctx, codes))
                for i in range(start, end):
                    h[i], z[i] = engine(tokens[indices[i]])
                if dest:
                    tmp = dest.with_suffix('.tmp.npy')
                    np.save(tmp, np.column_stack((h[start:end], z[start:end])))
                    tmp.replace(dest)
            print(f'{Path(model).name}: {end}/{len(indices)}', flush=True)
    return h, z


def model_path(path):
    if path:
        return path
    from huggingface_hub import hf_hub_download, list_repo_files
    repo = 't-tech/T-Decision-1-4B-GGUF'
    names = [name for name in list_repo_files(repo)
             if name.lower().endswith('q4_k_m.gguf') and 'mmproj' not in name.lower()]
    require(len(names) == 1, 'specify the local T-Decision Q4_K_M file with --model')
    return Path(hf_hub_download(repo, names[0]))


def verify_readout(h, z, weights):
    # CUDA can quantize its activations for matrix products. Compare centered logits.
    err = (h @ weights.T) - z
    err -= err.mean(1, keepdims=True)
    value = float(np.sqrt(np.mean(err**2)))
    require(np.isfinite(value) and value < 0.35, f'readout/logit RMSE too high: {value}')
    return value


def experiment(a):
    rows = data.load_teacher(a.teacher)
    kinds, teacher, gold = data.arrays(rows)
    train, valid, test = data.partitions(rows)
    if a.fit_size:
        require(0 < a.fit_size <= len(train), 'fit-size outside training partition')
        train = np.random.default_rng(42).choice(train, a.fit_size, replace=False)
    print('split sizes (fit, validation, test)', len(train), len(valid), len(test))
    ref = data.reference(a.reference, rows) if a.reference else None
    if a.audit:
        print('Gemini Decision 2 correct', int((teacher.argmax(1) == gold).sum()), '/', len(rows))
        if ref is not None:
            print('reference correct', int((ref == gold).sum()), '/', len(rows))
        return

    model = model_path(a.model)
    encoder = data.Encoder(a.assets)
    codes = encoder.codes
    head = Head(model, codes)
    tokens = [encoder.encode(r['input'], i < 16) for i, r in enumerate(rows)]
    longest = max(map(len, tokens))
    print('input tokens: max', longest, 'total', sum(map(len, tokens)), flush=True)
    require(longest <= a.ctx, f'increase --ctx to at least {longest}; no truncation')
    require(len({x.tobytes() for x in tokens}) == len(rows), 'duplicate tokenized prompts')
    fingerprint = sha(model)
    run = a.out
    run.mkdir(exist_ok=True, parents=True)
    final = run / 'T-Decision-JP-Q4_K_M.gguf'
    report_path = run / 'report.json'
    require(not final.exists() and not report_path.exists(), 'use a new --out for a completed run')
    # Smoke examples only from the fit partition. Check all supported task types.
    smoke = np.concatenate([train[kinds[train] == k][:16] for k in data.KINDS])
    smoke = np.unique(np.append(smoke, train[np.argmax([len(tokens[i]) for i in train])]))
    h0, z0 = gather(model, a, tokens, codes, smoke)
    err = verify_readout(h0, z0, head.w)
    pred = top(z0, kinds[smoke])
    print('smoke: centered logit RMSE', err, 'teacher agreement',
          float((pred == teacher[smoke].argmax(1)).mean()))
    require(np.mean(pred == teacher[smoke].argmax(1)) >= 0.80, 'check model, label order or prompt')
    if ref is not None:
        require(np.mean(pred == ref[smoke]) >= .94, 'reference mismatch in smoke check')
    if a.smoke:
        return

    # Keep the independent student predictions out of the fit and selection functions.
    # Skip unused fit prompts in few-shot mode. Keep stable indexes for gold reporting.
    include = np.sort(np.concatenate((train, valid, test)))
    key = data.digest('cache-v2', fingerprint, codes.tolist(), a.ctx, a.layers, include.tolist(),
                      [hashlib.sha256(x.tobytes()).hexdigest() for x in tokens],
                      sha(Path(__file__).with_name('bridge.cpp')))
    cache = run / 'features' / key
    cache.mkdir(exist_ok=True, parents=True)
    hf, zf = gather(model, a, tokens, codes, include, cache)
    h = np.full((len(rows), WIDTH), np.nan, np.float32)
    z = np.full((len(rows), 3), np.nan, np.float32)
    h[include], z[include] = hf, zf
    err = verify_readout(hf, zf, head.w)
    del hf, zf
    report = dict(source_sha256=fingerprint, cache_key=key, ctx=a.ctx, layers=a.layers,
                  tokenizer_revision=data.REVISION, code_ids=codes.tolist(), head_type=head.dtype,
                  centered_logit_rmse=err,
                  sizes=dict(fit=len(train), validation=len(valid), test=len(test)),
                  baseline_validation=metrics(z[valid], kinds[valid], teacher[valid], gold[valid]))
    if ref is not None:
        agreement = float(np.mean(ref[train] == top(z[train], kinds[train])))
        report['fit_reference_agreement'] = agreement
        require(agreement >= .99, f'baseline mismatch ({agreement:.2%}); check model/prompt')
    show('validation original', report['baseline_validation'])
    print('CPU ridge search (27 quantized edits)', flush=True)
    calibration = h[np.random.default_rng(42).permutation(train)[:1024]]
    best, report['candidates'] = search(h, z, kinds, teacher, train, valid,
                                        lambda d: head.calibrated(d, calibration))
    chosen = None
    report['status'] = 'keep_original'
    if best is not None:
        info, raw = best
        report['selected'] = info
        require(sha(model) == fingerprint, 'source changed during fit')
        with tempfile.TemporaryDirectory(dir=run) as tmp:
            candidate = Path(tmp) / 'candidate.gguf'
            head.export(candidate, raw)
            reread = Head(candidate, codes)
            require(np.array_equal(raw, reread.raw), 'edited rows did not round-trip')
            hv, zv = gather(candidate, a, tokens, codes, valid)
            verify_readout(hv, zv, reread.w)
            require(np.allclose(hv, h[valid], rtol=1e-3, atol=1e-3),
                    'hidden states changed unexpectedly after the head-only edit')
            result = metrics(zv, kinds[valid], teacher[valid], gold[valid])
            report['reloaded_validation'] = result
            show('validation reloaded', result)
            if acceptable(report['baseline_validation'], result):
                # Freeze the selection before looking at held-out predictions.
                ht, chosen = gather(candidate, a, tokens, codes, test)
                verify_readout(ht, chosen, reread.w)
                report.update(status='edited', edited_sha256=sha(candidate))
                os.link(candidate, final)
    report['baseline_test'] = metrics(z[test], kinds[test], teacher[test], gold[test])
    show('test original', report['baseline_test'])
    if chosen is not None:
        report['edited_test'] = metrics(chosen, kinds[test], teacher[test], gold[test])
        show('test edited', report['edited_test'])
        before = top(z[test], kinds[test]) == gold[test]
        after = top(chosen, kinds[test]) == gold[test]
        report.update(fixed=int((~before & after).sum()), regressed=int((before & ~after).sum()))
        print('Validation passed. Inspect held-out accuracy before use:', final)
    else:
        print('No validation gain after quantization. Original retained, no GGUF exported.')
    save_report(report_path, report)
    print('Report:', report_path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher', required=True, type=Path, help='Gemini Decision 2 JSONL[.gz]')
    p.add_argument('--model', type=Path, help='T-Decision-1-4B Q4_K_M GGUF')
    p.add_argument('--reference', type=Path, help='optional old Q4_K_M JSONL for parity checks only')
    p.add_argument('--assets', type=Path, help='local pinned tokenizer directory')
    p.add_argument('--ctx', type=int, default=1024)
    p.add_argument('--layers', type=int, default=99)
    p.add_argument('--out', default=Path('run'), type=Path)
    p.add_argument('--fit-size', type=int, help='subsample fit rows only, fixed seed 42')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--smoke', action='store_true')
    group.add_argument('--audit', action='store_true')
    a = p.parse_args()
    require(a.fit_size is None or a.fit_size >= 128, 'fit-size must be >= 128')
    require(0 <= a.layers <= 999 and 1 <= a.ctx <= 32768, 'invalid context/GPU layers')
    experiment(a)


if __name__ == '__main__':
    main()
