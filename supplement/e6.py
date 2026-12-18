"""Native sparse A2GNN-MMD adaptation for our source-only selection protocol."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path("core").resolve()))
from audit import csv_rows, sha256
from formal import load_json, stamp, status, write_json
from train import graph_from, macro40, seed_all, split_source, state_hash, tensor_state


def propagate(x, adj, power):
    for _ in range(power):
        x = torch.sparse.mm(adj, x)
    return x


class A2Net(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.encoder = nn.Linear(cfg["input_dim"], cfg["hidden_dim"])
        self.classifier = nn.Linear(cfg["hidden_dim"], cfg["num_classes"])
        for layer in (self.encoder, self.classifier):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.dropout = cfg["dropout"]

    def hidden(self, px):
        return F.dropout(self.encoder(px).relu(), self.dropout, self.training)

    def logits(self, h, adj, power):
        lin = F.linear(h, self.classifier.weight)
        return propagate(lin, adj, power) + self.classifier.bias


def mmd5(s, t):
    x = torch.cat([s, t])
    square = (x*x).sum(1)
    d = (square[:, None] + square[None, :] - 2*(x @ x.T)).clamp_min(0)
    # The biased estimator includes diagonals, with exact zero self-distance.
    d = d - torch.diag_embed(d.diag())
    size, n = len(x), len(s)
    scale = (d.detach().sum() + 1e-6) / (size*(size-1))
    kernel = sum(torch.exp(-d / (scale*2**k)) for k in (-2, -1, 0, 1, 2))
    return (kernel[:n, :n].mean() + kernel[n:, n:].mean()
            - kernel[:n, n:].mean() - kernel[n:, :n].mean())


def selftest():
    torch.manual_seed(5)
    x = torch.rand(7, 4)
    w, bias = torch.rand(4, 3), torch.rand(3)
    adj = torch.rand(7, 7).to_sparse().coalesce()
    adj = (adj / 7).coalesce()
    direct = propagate(x @ w, adj, 4) + bias
    cached = propagate(x, adj, 4) @ w + bias
    torch.testing.assert_close(direct, cached)
    s, t = torch.rand(6, 3, requires_grad=True), torch.rand(6, 3)
    torch.testing.assert_close(mmd5(s, s), torch.tensor(0.))
    torch.testing.assert_close(mmd5(s, t), mmd5(t, s))
    torch.testing.assert_close(mmd5(s, t), mmd5(s*3, t*3), atol=1e-5, rtol=1e-4)
    mmd5(s, t).backward()
    assert torch.isfinite(s.grad).all()


def train(inputs, root, source, target, seed, gamma, cfg, aux, prefix):
    key = f"{source}{target}_{prefix}_s{seed}"
    out = root / "runs" / key
    if out.exists():
        if status(out)["status"] != "ok":
            raise ValueError(f"prior failed run: {out}")
        return
    out.mkdir(parents=True)
    meta = dict(run_id=key, source=source, target=target, seed=seed, model=prefix, gamma=gamma,
                status="running", started_at=stamp())
    write_json(out / "status.json", meta)
    print("START", key, stamp(), flush=True)
    device = torch.device("cuda")
    try:
        free, _ = torch.cuda.mem_get_info(device)
        if free < 12 * 2**30:
            raise RuntimeError("not enough free GPU memory")
        seed_all(seed)
        tp = cfg["training"]
        s_ids, gs = graph_from(inputs / "graphs" / f"{source}.npz", device, "gcn")
        t_ids, gt = graph_from(inputs / "graphs" / f"{target}.npz", device, "gcn")
        source_path = inputs / "source_labels" / f"{source}.npz"
        with np.load(source_path, allow_pickle=False) as z:
            assert np.array_equal(z["ids"], s_ids)
            train_idx, val_idx = split_source(z["labels"], cfg["dataset"])
            y = torch.as_tensor(z["labels"], dtype=torch.long, device=device)
        tr = torch.as_tensor(train_idx, device=device)
        va = torch.as_tensor(val_idx, device=device)
        net = A2Net(tp).to(device)
        init = state_hash(tensor_state(net))
        opt = torch.optim.Adam(net.parameters(), lr=tp["lr"], weight_decay=tp["weight_decay"])
        c = aux["classifier_propagations"]
        rng = np.random.default_rng(seed + 1000)
        m = min(len(tr), len(t_ids), aux["sample_per_domain"])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            xt = propagate(gt.x, gt.adj, aux["target_propagations"])
            xs = propagate(gs.x, gs.adj, aux["source_propagations"])
        torch.cuda.synchronize()
        prop_s = time.perf_counter() - t0
        torch.cuda.reset_peak_memory_stats()
        best, best_epoch = float("-inf"), 0
        ckpt = out / "best.pt"
        start = time.perf_counter()
        with (out / "train.csv").open("w", encoding="utf-8", newline="") as log:
            w = csv.writer(log)
            w.writerow(["epoch", "steps", "loss_cls", "loss_align", "loss_total",
                        "source_val_macro_f1_40", "epoch_s", "peak_alloc_mib"])
            for epoch in range(1, tp["max_epochs"] + 1):
                t0 = time.perf_counter()
                net.train()
                opt.zero_grad(set_to_none=True)
                h = net.hidden(xs)
                cls = F.cross_entropy(net.logits(h, gs.adj, c)[tr], y[tr])
                al = torch.zeros_like(cls)
                if gamma:
                    si = torch.as_tensor(rng.choice(train_idx, m, replace=False), device=device)
                    ti = torch.as_tensor(rng.choice(len(t_ids), m, replace=False), device=device)
                    # A separate source dropout draw matches the reference bottleneck pass.
                    # Preserve the supervised RNG stream of the paired ablation.
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        torch.cuda.manual_seed(seed*10000 + epoch)
                        al = mmd5(net.hidden(xs[si]), net.hidden(xt[ti]))
                objective = cls + gamma*al
                if not torch.isfinite(objective):
                    raise FloatingPointError(f"nonfinite loss at epoch {epoch}")
                objective.backward()
                opt.step()
                net.eval()
                with torch.no_grad():
                    f = macro40(y[va], net.logits(net.hidden(xs), gs.adj, c)[va].argmax(1),
                                tp["num_classes"])
                if f > best:
                    best, best_epoch = f, epoch
                    torch.save(tensor_state(net), ckpt)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() / 2**20
                w.writerow([epoch, 1, cls.item(), al.item(), objective.item(), f,
                            time.perf_counter()-t0, peak])
                if epoch - best_epoch >= tp["patience"]:
                    break
        train_s = time.perf_counter()-start
        net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        net.eval()
        with torch.no_grad():
            pred = net.logits(net.hidden(xt), gt.adj, c).argmax(1).cpu().numpy()
        file = out / f"pred_{target}.csv"
        csv_rows(file, ("node_id", "pred_class"), zip(t_ids, pred))
        meta.update(status="ok", best_epoch=best_epoch, epochs_run=epoch, steps=epoch,
                    train_s=train_s, propagation_s=prop_s, peak_alloc_mib=peak,
                    best_source_val=best, initial_backbone_sha256=init, source_labels_sha256=sha256(source_path),
                    split_train_global_ids_sha256=hashlib.sha256(s_ids[train_idx].tobytes()).hexdigest(),
                    split_valid_global_ids_sha256=hashlib.sha256(s_ids[val_idx].tobytes()).hexdigest(),
                    best_checkpoint_sha256=sha256(ckpt), predictions_sha256={target: sha256(file)},
                    target_labels_loaded=False, gpu=torch.cuda.get_device_name(), torch=torch.__version__)
        print("OK", key, epoch, best_epoch, round(train_s, 1), flush=True)
    except Exception as ex:
        meta.update(status="failed", error=repr(ex))
        raise
    finally:
        meta["finished_at"] = stamp()
        write_json(out / "status.json", meta)


def run(original, root):
    selftest()
    config = Path("protocol.json")
    p = json.loads(load_json(config))
    aux = p["e6"]
    cfg = json.loads(load_json(original / "experiment/protocol.json"))
    cfg["training"].update(p["training_overrides"])
    root.mkdir(parents=True, exist_ok=True)
    inputs = original / "prepared"
    prior_freeze = original / "experiment/freeze.json"
    hashes = json.loads(load_json(prior_freeze))["hashes"]
    for file in ("audit.py", "train.py", "formal.py"):
        if sha256(Path("core") / file) != hashes[file]:
            raise ValueError(f"original dependency changed: {file}")
    for file, h in hashes.items():
        if file.startswith("prepared/") and sha256(original / file) != h:
            raise ValueError(f"original input changed: {file}")
    protocol_record = dict(original_freeze=sha256(prior_freeze),
                           addon_protocol_sha256=sha256(config), e6_runner_sha256=sha256(__file__),
                           method=aux, training=cfg["training"], task_count=3, run_count=18)
    freeze = root / "freeze.json"
    if freeze.exists() and json.loads(load_json(freeze)) != protocol_record:
        raise ValueError("E6 freeze changed")
    if not freeze.exists():
        write_json(freeze, protocol_record)
    states, predictions = {}, {}
    for task in cfg["dataset"]["tasks"]:
        s, t = task.split("-")
        if s == "B" and not (root / "source_a_seal.json").exists():
            write_json(root / "source_a_seal.json", states)
        for seed in aux["seeds"]:
            pair = {}
            for name, weight in (("a2gnn_no_mmd", 0.), ("a2gnn_mmd", aux["gamma"])):
                train(inputs, root, s, t, seed, weight, cfg, aux, name)
                key = f"{s}{t}_{name}_s{seed}"
                out = root / "runs" / key
                st = status(out)
                pair[name] = st
                states[key] = sha256(out / "status.json")
                file = out / f"pred_{t}.csv"
                h = sha256(file)
                if h != st["predictions_sha256"][t]:
                    raise ValueError(f"predictions changed: {file}")
                predictions[str(file.relative_to(root))] = h
            for k in ("initial_backbone_sha256", "split_train_global_ids_sha256",
                      "split_valid_global_ids_sha256"):
                if pair["a2gnn_no_mmd"][k] != pair["a2gnn_mmd"][k]:
                    raise ValueError("E6 unpaired provenance")
    assert len(predictions) == len(states) == 18
    write_json(root / "seal.json", dict(time=stamp(), predictions=predictions, states=states))
    print("E6 SEALED", len(states), len(predictions), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, default=Path.home() / "gda-arxiv")
    p.add_argument("--output", type=Path, default=Path("E6"))
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        selftest()
        print("E6 CPU tests passed")
    else:
        run(args.original, args.output)
