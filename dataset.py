"""Paired, text-only Japanese decisions. No user data is downloaded or uploaded here."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

MODEL = 't-tech/T-Decision-1-4B'
REVISION = 'fbbd10e0b9298fa3b4dd2db47059b39cebbd97ae'
PROFILE = 'fa94707ecb2014395f24a69e1361bf20ef275aca80baae88a0707ce387a5e025'
KINDS = ('choice', 'noul', 'score')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(*values):
    return hashlib.sha256(canonical(values).encode()).hexdigest()


def records(path):
    with (gzip.open if str(path).endswith('.gz') else open)(path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def ordered(r, key):
    names = [o['label'] for o in r['input']['options']]
    labels = r['labels']
    require(len(set(names)) == len(names) == len(labels) and set(labels) == set(names),
            f"label mismatch: {r['id']}")
    p = np.asarray(r[key], dtype=float)
    require(p.shape == (len(names),) and np.all((0 <= p) & (p <= 1)) and abs(p.sum()-1) < 1e-4,
            f"invalid {key}: {r['id']}")
    return (p / p.sum())[[labels.index(k) for k in names]]


def signature(rows):
    # Independent of file order, transport metadata and key ordering.
    return digest(sorted((r['id'], r['group_id'], r['input'],
                          np.round(ordered(r, 'teacher_probs'), 9).tolist()) for r in rows))


def validate(rows):
    seen, prompts = set(), set()
    for r in rows:
        x = r['input']
        require(r['id'] and r['group_id'] and r['id'] not in seen, 'missing group or duplicate id')
        seen.add(r['id'])
        sig = digest(x)
        require(sig not in prompts, 'duplicate input')
        prompts.add(sig)
        require(not x.get('images') and not r.get('images') and x['type'] in KINDS, 'text only')
        n = len(x['options'])
        if x['type'] == 'noul':
            require([o['label'] for o in x['options']] == ['false', 'true'], 'unexpected noul order')
        else:
            require(n == 3, 'this experiment expects 3-way choice/score')
        ordered(r, 'teacher_probs')
        ordered(r, 'probabilities')


def load_teacher(path):
    rows = list(records(path))
    validate(rows)
    require(len(rows) == 10000 and signature(rows) == '8c43d288a386ad0e0d0cdcaf6ad5e8dba6ae429d2a789cbc60ac3bcbe85eb30d',
            'expected the original Gemini Decision 2 Japanese 10k, not a student or hybrid file')
    return sorted(rows, key=lambda r: r['id'])


def partitions(rows):
    # Split the entire group, including different question types.
    from collections import Counter
    groups = Counter(r['group_id'] for r in rows)
    # Large groups (one has 598 items) must not dominate a holdout.
    capacity = np.array([0.8, 0.1, 0.1]) * len(rows)
    used = np.zeros(3)
    assign = {}
    for key in sorted(groups, key=lambda g: (-groups[g], digest('jp-v1', g))):
        ratio = (used + groups[key]) / capacity
        if np.any(ratio <= 1):
            ratio[ratio > 1] = np.inf
        idx = int(np.argmin(ratio))
        used[idx] += groups[key]
        assign[key] = idx
    v = np.array([assign[r['group_id']] for r in rows])
    return tuple(np.flatnonzero(v == i) for i in range(3))


def arrays(rows):
    kinds = np.array([r['input']['type'] for r in rows])
    targets = np.zeros((len(rows), 3))
    gold = np.empty(len(rows), dtype=int)
    for i, r in enumerate(rows):
        p = ordered(r, 'teacher_probs')
        targets[i, :len(p)] = p
        gold[i] = ordered(r, 'probabilities').argmax()
    return kinds, targets, gold


def reference(path, rows):
    data = list(records(path))
    by_id = {r['id']: r for r in data}
    require(len(rows) == len(by_id) == len(data), 'reference size/duplicate error')
    top = []
    for r in rows:
        ref = by_id[r['id']]
        require(ref['input'] == r['input'] and ref['group_id'] == r['group_id'], 'reference mismatch')
        top.append(ordered(ref, 'teacher_probs').argmax())
    return np.array(top)


def text(value):
    return value if isinstance(value, str) else canonical(value)


def prompt(x, labels):
    choices = [f"{code}: {text(o.get('description') or o['label'])}"
               for code, o in zip(labels, x['options'])]
    return '\n'.join(['Decide using the state below. Return only the label of the best option.',
                      'State:', canonical(x['state']), 'Question:', text(x.get('instructions') or ''),
                      'Options:', *choices])


class Encoder:
    def __init__(self, assets=None):
        from transformers import AutoTokenizer
        if not assets:
            from huggingface_hub import snapshot_download
            assets = snapshot_download(MODEL, revision=REVISION,
                                       allow_patterns=['*.json', '*.jinja', '*.txt'])
        blob = (Path(assets) / 'new256-profile.json').read_bytes()
        require(hashlib.sha256(blob).hexdigest() == PROFILE, 'incompatible New256 profile')
        profile = json.loads(blob)
        self.labels = profile['labels'][:3]
        self.codes = np.array(profile['token_ids'][:3], dtype=np.int32)
        self.tok = AutoTokenizer.from_pretrained(str(assets), local_files_only=True,
                                                trust_remote_code=False)

    def encode(self, x, verify=False):
        message = dict(role='user', content=prompt(x, self.labels))
        body = self.tok.apply_chat_template([message], tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        ids = self.tok.encode(body, add_special_tokens=False)
        if verify:
            for code, token in zip(self.labels, self.codes):
                require(self.tok.encode(body + code, add_special_tokens=False) == ids + [int(token)],
                        'New256 boundary mismatch')
        return np.asarray(ids, dtype=np.int32)
