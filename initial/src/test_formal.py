"""Check neighbor sampling and evaluation invariants before the formal run."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from audit import induced_graph
from sampling import SampleGraph
from score import calc_metrics
from train import Backbone, graph_from


class FormalTests(unittest.TestCase):
    def test_sampled_aggregation(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "toy.npz"
            rng = np.random.default_rng(42)
            n = 16
            x = rng.normal(size=(n, 128)).astype(np.float32)
            edges = np.column_stack((np.zeros(n-2, dtype=np.int64), np.arange(1, n-1)))
            ids, csr = induced_graph(np.zeros(n), edges, 0)
            np.savez(p, ids=ids, x=x, year=np.full(n, 2015),
                     indices=csr.indices, indptr=csr.indptr)
            device = torch.device("cpu")
            s = SampleGraph(p, device)
            src, adj = s.block(np.array([0, 15]), 5, rng)
            self.assertEqual(adj._nnz(), 5)
            self.assertEqual(len(src), 7)
            self.assertEqual(len(np.unique(src)), len(src))
            params = json.loads(Path("protocol.json").read_text(encoding="utf-8"))["training"]
            net = Backbone("sage", params).eval()
            seeds = np.array([15, 0, 3, 7])
            _, g = graph_from(p, device, "sage")
            h, logits, _ = s.encode(net, seeds, [30, 30], rng)
            torch.testing.assert_close(net(g)[seeds], logits)
            torch.testing.assert_close(net.hidden(g)[seeds], h)
            logits.sum().backward()
            self.assertIsNotNone(net.first.root.weight.grad)

    def test_metric_labels_absent(self):
        mat = np.zeros((40, 40), dtype=int)
        mat[:2, :2] = [[1, 1], [0, 2]]
        metrics, f1 = calc_metrics(mat)
        self.assertAlmostEqual(metrics["accuracy"], .75)
        self.assertAlmostEqual(metrics["macro_f1_40"], (2/3 + 4/5) / 40)
        self.assertAlmostEqual(metrics["macro_f1_supported"], (2/3 + 4/5) / 2)
        self.assertEqual(metrics["n_classes_supported"], 2)
        self.assertEqual(f1[39], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
