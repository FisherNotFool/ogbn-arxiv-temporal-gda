"""Uniform, without-replacement neighbor sampling from sorted CSR rows."""

import numpy as np
import torch


class SampleGraph:
    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as raw:
            if set(raw.files) != {"ids", "year", "x", "indptr", "indices"}:
                raise ValueError("sampled graph has unexpected fields")
            self.ids = raw["ids"]
            self.x = torch.as_tensor(raw["x"], dtype=torch.float32, device=device)
            self.indptr = raw["indptr"].astype(np.int64)
            self.indices = raw["indices"].astype(np.int64)
        self.device = device

    def block(self, dst, k, rng):
        starts = self.indptr[dst]
        degree = self.indptr[dst + 1] - starts
        n = len(dst)
        low = np.flatnonzero(degree <= k)
        high = np.flatnonzero(degree > k)
        widths = degree[low]
        low_rows = np.repeat(low, widths)
        offsets = np.arange(widths.sum()) - np.repeat(widths.cumsum() - widths, widths)
        low_positions = starts[low_rows] + offsets
        # Floyd sampling over each independent high-degree neighbor row.
        sampled = np.empty((len(high), k), dtype=np.int64)
        for j in range(k):
            hi = degree[high] - k + j
            draw = rng.integers(hi + 1)
            dup = (draw[:, None] == sampled[:, :j]).any(axis=1)
            sampled[:, j] = np.where(dup, hi, draw)
        row = np.r_[low_rows, np.repeat(high, k)]
        neighbor = self.indices[np.r_[low_positions, (starts[high, None] + sampled).ravel()]]
        touched, inv = np.unique(np.r_[dst, neighbor], return_inverse=True)
        order = np.ones(len(touched), dtype=bool)
        order[inv[:n]] = False
        src = np.r_[dst, touched[order]]
        local = np.empty(len(touched), dtype=np.int64)
        local[inv[:n]] = np.arange(n)
        local[order] = np.arange(n, len(src))
        weight = 1.0 / np.minimum(degree[row], k)
        adj = torch.sparse_coo_tensor(
            np.stack((row, local[inv[n:]])), weight, (n, len(src)),
            device=self.device, dtype=torch.float32
        ).coalesce()
        return src, adj

    def encode(self, net, seeds, fanout, rng, classify=True):
        prefix, a0 = self.block(seeds, fanout[0], rng)
        src, a1 = self.block(prefix, fanout[1], rng)
        x = self.x[torch.as_tensor(src, device=self.device)]
        h = (net.first.first(torch.sparse.mm(a1, x))
             + net.first.root(x[:len(prefix)])).relu()
        logits = None
        if classify:
            dropped = torch.nn.functional.dropout(h, net.dropout, net.training)
            logits = net.last.first(torch.sparse.mm(a0, dropped)) + net.last.root(dropped[:len(seeds)])
        return h[:len(seeds)], logits, a0._nnz() + a1._nnz()
