"""Analytical readout edits. No backpropagation and no donor weights."""
import numpy as np

from dataset import KINDS, require


def masked(z, kinds):
    out = z.astype(np.float64, copy=True)
    out[kinds == 'noul', 2] = -np.inf
    return out


def top(z, kinds):
    return masked(z, kinds).argmax(axis=1)


def log_probs(z, kinds):
    x = masked(z, kinds)
    x -= x.max(1, keepdims=True)
    x -= np.log(np.exp(x).sum(1, keepdims=True))
    x[kinds == 'noul', 2] = 0
    return x


def metrics(z, kinds, teacher, gold=None):
    pred = top(z, kinds)
    hit = pred == teacher.argmax(1)
    kl = (teacher * (np.log(teacher.clip(1e-30)) - log_probs(z, kinds))).sum(1)
    result = {}
    for task in (*KINDS, 'all'):
        m = kinds == task if task != 'all' else np.ones(len(z), dtype=bool)
        if not m.any():
            continue
        row = dict(n=int(m.sum()), agree=int(hit[m].sum()), kl=float(kl[m].mean()))
        if gold is not None:
            row.update(correct=int((pred[m] == gold[m]).sum()), accuracy=float((pred[m] == gold[m]).mean()))
        result[task] = row
    return result


def acceptable(base, new):
    # Teacher only. A validation gain must not be paid for by another task.
    return (new['all']['agree'] > base['all']['agree']
            and new['all']['kl'] <= base['all']['kl']
            and all(new[k]['agree'] >= base[k]['agree'] for k in KINDS))


def directions(h, z, kinds, teacher):
    """Fit two orthogonal contrasts. The second is invisible to 2-way softmax.

    The direct target transfers bounded teacher log odds. A separate conservative
    target changes only insufficient teacher margins. Other rows anchor the edit.
    """
    h = h.astype(np.float64)
    binary = kinds == 'noul'
    # Columns span the centered 3-class logit space.
    axes = np.array([[-1., -1.], [1., -1.], [0., 2.]]) / np.sqrt([2., 6.])
    logt = np.log(teacher.clip(1e-6))
    winner = teacher.argmax(1)
    row = np.arange(len(h))
    # We clamp *relative* logit changes, independent of arbitrary logit offsets.
    soft = logt - z
    soft -= soft[row, winner, None]
    soft = np.clip(soft, -4, 4)
    # Pairwise deficit relative to the teacher's top label, capped for outliers.
    gaps = logt[row, winner, None] - logt
    margin = np.clip(z[row, winner, None] - z - np.minimum(1.5, gaps), -5, 0)
    # A binary-only candidate leaves the third row byte-identical. Nonbinary
    # examples still penalize movement of the first contrast.
    target = np.column_stack([soft @ axes, margin @ axes,
                              (margin @ axes[:, 0]) * binary])
    mismatch = top(z, kinds) != winner
    weight = 1. + 3. * mismatch
    # Two design matrices share one Gram matrix each across correction targets.
    for ridge in (0.3, 3., 30.):
        w = np.zeros((h.shape[1], 5))
        for cols, valid in [([0, 2, 4], np.ones(len(h), bool)), ([1, 3], ~binary)]:
            x = h[valid]
            xt = x.T * weight[valid]
            gram = xt @ x
            scale = np.trace(gram) / len(gram)
            require(scale > 0, 'degenerate hidden states')
            gram.flat[::len(gram)+1] += ridge * scale
            w[:, cols] = np.linalg.solve(gram, xt @ target[valid][:, cols])
        for name, j in [('bounded', 0), ('margin', 2), ('binary', 4)]:
            delta = axes[:, :1] @ w[:, j:j+1].T if j == 4 else axes @ w[:, j:j+2].T
            yield name, ridge, delta


def search(h, z, kinds, teacher, train, valid, project):
    """No test indexes or gold labels are consumed by selection."""
    require(not np.intersect1d(train, valid).size, 'overlapping split')
    kv, tv, zv, hv = kinds[valid], teacher[valid], z[valid], h[valid]
    baseline = metrics(zv, kv, tv)
    best, key, trace = None, None, []
    for name, ridge, delta in directions(h[train], z[train], kinds[train], teacher[train]):
        for alpha in (0.5, 1., 1.5):
            actual, raw = project(delta * alpha)
            trial = metrics(zv + hv @ actual.T, kv, tv)
            info = dict(mode=name, ridge=ridge, alpha=alpha, validation_estimate=trial,
                        edit_norm=float(np.linalg.norm(actual)))
            trace.append(info)
            rank = (trial['all']['agree'], -trial['all']['kl'], -info['edit_norm'])
            if acceptable(baseline, trial) and (key is None or rank > key):
                best, key = (info, raw), rank
    return best, trace
