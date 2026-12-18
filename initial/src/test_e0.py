"""CPU micro-tests; no real data or labels."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from audit import induced_graph, partition
from train import Graph, Reverse, macro40, mmd, train_one


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        config = Path(__file__).resolve().parent.parent / "protocol.json"
        if not config.is_file():
            config = Path(__file__).resolve().parent / "protocol.json"
        cls.cfg = json.loads(config.read_text(encoding="utf-8"))

    def test_partition_and_isolates(self):
        domain = partition(np.array([2015, 2014, 2015, 2017, 2018, 2019]),
                           self.cfg["dataset"]["year_domains"])
        ids, a = induced_graph(domain, np.array([[0, 1], [1, 0], [1, 1], [4, 1]]), 0)
        np.testing.assert_array_equal(ids, [0, 1, 2])
        np.testing.assert_array_equal(a.toarray(), [[0, 1, 0], [1, 0, 0], [0, 0, 0]])
        x = np.array([[1], [2], [7]], dtype=np.float32)
        for model, expected in [("sage", [2, 1, 0]), ("gcn", [1.5, 1.5, 7])]:
            g = Graph(x, a.indices, a.indptr, torch.device("cpu"), model)
            torch.testing.assert_close(torch.sparse.mm(g.adj, g.x).flatten(),
                                       torch.tensor(expected, dtype=torch.float32))

    def test_alignment(self):
        x = torch.tensor([[1., 2.], [2., 1.]], requires_grad=True)
        Reverse.apply(x, .1).square().sum().backward()
        torch.testing.assert_close(x.grad, -.2*x.detach())
        sigmas = self.cfg["alignment"]["mmd"]["sigma"]
        self.assertAlmostEqual(mmd(x, x, sigmas).item(), 0, places=6)
        self.assertGreater(mmd(x, -x, sigmas).item(), 0)
        self.assertAlmostEqual(macro40(torch.tensor([0, 1]), torch.tensor([0, 1]), 40),
                               2/40, places=6)

    def test_label_isolation_and_paired_init(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "graphs").mkdir()
            (root / "source_labels").mkdir()
            rng = np.random.default_rng(0)
            n = 6
            domain = np.repeat([0, 1, 2], n)
            edges = np.column_stack((np.arange(3*n-1), np.arange(1, 3*n)))
            for i, key in enumerate("ABC"):
                ids, a = induced_graph(domain, edges, i)
                np.savez(root / "graphs" / f"{key}.npz", ids=ids, year=np.full(n, 2015 + i),
                         x=rng.normal(size=(n, 128)).astype(np.float32),
                         indices=a.indices, indptr=a.indptr)
            y = np.array([0, 0, 1, 1, 1, 0])
            np.savez(root / "source_labels" / "A.npz", ids=np.arange(n), labels=y)
            base = dict(source="A", eval_targets="C", seed="42", mode="full",
                        lambda_mmd="1", grl=".1")
            states = {}
            for model in ("mlp", "gcn", "sage", "sage_mmd", "sage_dann"):
                out = root / model
                out.mkdir()
                row = {**base, "model": model,
                       "adapt_target": "C" if "_" in model else ""}
                states[model] = train_one(row, self.cfg, root, out,
                                          torch.device("cpu"), smoke=True)
            self.assertEqual(len({states[model]["initial_backbone_sha256"] for model in
                                  ("sage", "sage_mmd", "sage_dann")}), 1)
            # Even if an unrelated label file is present, the runner must ignore it.
            np.savez(root / "source_labels" / "C.npz", ids=np.arange(2*n, 3*n), labels=y[::-1])
            out = root / "replay"
            out.mkdir()
            train_one({**base, "model": "sage_mmd", "adapt_target": "C"}, self.cfg,
                      root, out, torch.device("cpu"), smoke=True)
            self.assertEqual((out / "pred_C.csv").read_bytes(),
                             (root / "sage_mmd" / "pred_C.csv").read_bytes())
            traces = []
            for folder in ("sage_mmd", "replay"):
                with (root / folder / "train.csv").open() as file:
                    traces.append([row["loss_total"] for row in csv.DictReader(file)])
            self.assertEqual(*traces)


if __name__ == "__main__":
    unittest.main(verbosity=2)
