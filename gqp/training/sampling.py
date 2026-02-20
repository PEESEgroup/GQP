import math
from typing import Generator, Optional
import numpy as np


def _balanced_batches_indices(y: np.ndarray, bs: int) -> Generator[np.ndarray, None, None]:
    if y.ndim > 1:
        y_flat = (y == 1).any(axis=1).astype(np.int64)
    else:
        y_flat = y
    pos_idx = np.where(y_flat == 1)[0]
    neg_idx = np.where(y_flat == 0)[0]
    n = len(y_flat)
    n_batches = math.ceil(n / bs)
    for _ in range(n_batches):
        half = bs // 2
        sel_p = np.random.choice(pos_idx, size=half, replace=(len(pos_idx) < half)) if len(pos_idx) > 0 else np.array([], dtype=int)
        sel_n = np.random.choice(neg_idx, size=bs - half, replace=(len(neg_idx) < bs - half)) if len(neg_idx) > 0 else np.array([], dtype=int)
        idx = np.concatenate([sel_p, sel_n])
        if len(idx) == 0:
            yield np.arange(0)
        else:
            yield idx


def _balanced_batches_indices_by_task_multi(y: np.ndarray, bs: int, steps: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    if y.ndim == 1:
        for idx in _balanced_batches_indices(y, bs):
            yield idx
        return

    N, T = y.shape
    task_ids = np.full(N, -1, dtype=np.int64)
    for t in range(T):
        if np.issubdtype(y.dtype, np.floating):
            mask = np.isfinite(y[:, t]) & (task_ids < 0)
        else:
            mask = (y[:, t] >= 0) & (task_ids < 0)
        task_ids[mask] = t

    remain = np.where(task_ids < 0)[0]
    if remain.size > 0:
        task_ids[remain] = rng.integers(0, T, size=remain.size)

    uniq_tasks = np.unique(task_ids)
    pools = {t: np.where(task_ids == t)[0] for t in uniq_tasks}
    if len(uniq_tasks) == 0:
        for _ in range(steps):
            yield np.arange(0)
        return

    for _ in range(steps):
        idx_list = []
        n_tasks = len(uniq_tasks)
        base = bs // n_tasks
        extra = bs - base * n_tasks
        for j, t in enumerate(uniq_tasks):
            take = base + (1 if j < extra else 0)
            if take <= 0:
                continue
            pool = pools.get(t, None)
            if pool is None or pool.size == 0:
                continue
            replace = pool.size < take
            sel = rng.choice(pool, size=take, replace=replace)
            idx_list.append(sel)
        if not idx_list:
            yield np.arange(0)
        else:
            yield np.concatenate(idx_list)


def _compute_groups(y: np.ndarray, mask: np.ndarray, by: str = "label", bins: int = 5) -> Optional[np.ndarray]:
    by = (by or "none").lower()
    if by == "none":
        return None

    comps = []
    if "label" in by:
        if np.issubdtype(y.dtype, np.floating):
            if y.ndim > 1:
                lab_cont = np.nanmean(y.astype(np.float64), axis=1)
            else:
                lab_cont = y.astype(np.float64)
            finite = np.isfinite(lab_cont)
            if not np.any(finite):
                comps.append(np.zeros((y.shape[0],), dtype=np.int64))
            else:
                if bins is None or bins <= 1:
                    bins = 5
                qs = np.quantile(lab_cont[finite], np.linspace(0, 1, bins + 1))
                edges = np.unique(qs)
                g = np.zeros((y.shape[0],), dtype=np.int64)
                if len(edges) > 2:
                    g[finite] = np.digitize(lab_cont[finite], edges[1:-1], right=True).astype(np.int64)
                comps.append(g)
        else:
            if y.ndim > 1:
                lab = (y == 1).any(axis=1).astype(np.int64)
            else:
                lab = y.astype(np.int64)
            comps.append(lab)
    if "length" in by:
        L = mask.sum(axis=1)
        if bins is None or bins <= 1:
            bins = 5
        qs = np.quantile(L, np.linspace(0, 1, bins + 1))
        edges = np.unique(qs)
        if len(edges) <= 2:
            b = np.zeros_like(L, dtype=np.int64)
        else:
            b = np.digitize(L, edges[1:-1], right=True).astype(np.int64)
        comps.append(b)

    if not comps:
        return None
    if len(comps) == 1:
        return comps[0]

    g = comps[0].astype(np.int64)
    for k in range(1, len(comps)):
        base = int(comps[k].max()) + 1
        g = g * base + comps[k]
    return g


def _uniform_batches_indices(groups: np.ndarray, bs: int, steps: int,
                             strict: bool = True, seed: Optional[int] = None):
    rng = np.random.default_rng(seed)
    N = len(groups)
    uniq = np.unique(groups)

    if strict:
        per = max(1, bs // len(uniq))
        group_to_pool = {g: np.where(groups == g)[0] for g in uniq}
        for _ in range(steps):
            idxs = []
            for j, g in enumerate(uniq):
                take = per if j < len(uniq) - 1 else (bs - per * (len(uniq) - 1))
                pool = group_to_pool[g]
                if len(pool) == 0:
                    continue
                sel = rng.choice(pool, size=take, replace=(len(pool) < take))
                idxs.append(sel)
            yield np.concatenate(idxs) if idxs else np.arange(0)
    else:
        counts = {g: int((groups == g).sum()) for g in uniq}
        w = np.array([1.0 / max(counts[int(gi)], 1) for gi in groups], dtype=np.float64)
        p = w / w.sum()
        all_idx = np.arange(N)
        for _ in range(steps):
            yield rng.choice(all_idx, size=bs, replace=True, p=p)


def batches_token(dummy_X, dummy_mask, y, bs, shuffle=True, balanced=False,
                  uniform_groups: Optional[np.ndarray] = None,
                  uniform_strict: bool = True,
                  steps_per_epoch: Optional[int] = None,
                  yield_indices: bool = False):
    N = len(y)
    if uniform_groups is not None:
        steps = int(steps_per_epoch) if steps_per_epoch else int(math.ceil(N / bs))
        for idx in _uniform_batches_indices(uniform_groups, bs, steps, strict=uniform_strict):
            if len(idx) == 0:
                continue
            if yield_indices:
                yield idx
            else:
                yield dummy_X[idx], dummy_mask[idx], y[idx]
        return

    if balanced:
        for idx in _balanced_batches_indices(y, bs):
            if len(idx) == 0:
                continue
            if yield_indices:
                yield idx
            else:
                yield dummy_X[idx], dummy_mask[idx], y[idx]
        return

    idx = np.arange(N)
    if shuffle:
        np.random.shuffle(idx)
    for i in range(0, N, bs):
        j = idx[i:i + bs]
        if len(j) == 0:
            continue
        if yield_indices:
            yield j
        else:
            yield dummy_X[j], dummy_mask[j], y[j]


__all__ = [
    "_balanced_batches_indices_by_task_multi",
    "_compute_groups",
    "batches_token",
]
