"""Sparse full-graph runner. Reads source labels only; never scores a target."""

import argparse
import csv
import gzip
import io
import json
import math
import platform
import random
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy import sparse
from torch import nn
from torch.nn import functional as F

from audit import csv_rows, sha256


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False


class Graph:
    def __init__(self, x, inds, indptr, device, model):
        self.x = torch.as_tensor(x, dtype=torch.float32, device=device)
        self.adj = None
        if model == "mlp":
            return
        n = len(x)
        a = sparse.csr_matrix((np.ones(len(inds), np.float32), inds, indptr),
                              shape=(n, n))
        if model == "gcn":
            a = a + sparse.eye(n, dtype=np.float32, format="csr")
        counts = np.diff(a.indptr).astype(np.float32)
        coo = a.tocoo()
        if model == "gcn":
            inv = 1 / np.sqrt(counts)
            weights = inv[coo.row] * inv[coo.col]
        else:
            weights = 1 / np.maximum(counts[coo.row], 1)
        self.adj = torch.sparse_coo_tensor(
            np.stack([coo.row, coo.col]), weights, (n, n),
            device=device, dtype=torch.float32
        ).coalesce()


class Layer(nn.Module):
    def __init__(self, d_in, d_out, kind):
        super().__init__()
        self.kind = kind
        self.first = nn.Linear(d_in, d_out, bias=kind != "gcn")
        if kind == "gcn":
            nn.init.xavier_uniform_(self.first.weight)
            self.bias = nn.Parameter(torch.zeros(d_out))
        if kind == "sage":
            self.root = nn.Linear(d_in, d_out, bias=False)

    def forward(self, x, adj):
        if self.kind == "mlp":
            return self.first(x)
        if self.kind == "gcn":
            return torch.sparse.mm(adj, self.first(x)) + self.bias
        return self.first(torch.sparse.mm(adj, x)) + self.root(x)


class Backbone(nn.Module):
    def __init__(self, kind, params):
        super().__init__()
        hidden = params["hidden_dim"]
        self.first = Layer(params["input_dim"], hidden, kind)
        self.last = Layer(hidden, params["num_classes"], kind)
        self.dropout = params["dropout"]

    def hidden(self, g):
        return self.first(g.x, g.adj).relu()

    def classify(self, h, g):
        return self.last(F.dropout(h, self.dropout, self.training), g.adj)

    def forward(self, g):
        return self.classify(self.hidden(g), g)


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, scale):
        ctx.scale = scale
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.scale * grad, None


def mmd(s, t, sigmas):
    s, t = (F.normalize(z, dim=1, eps=1e-12) for z in (s, t))

    def kernel(x, y):
        dist = ((x*x).sum(1)[:, None] + (y*y).sum(1)[None, :] - 2*x@y.T)
        dist = dist.clamp_min(0)
        return sum((-dist / (2 * sigma**2)).exp().mean()
                   for sigma in sigmas) / len(sigmas)

    return kernel(s, s) + kernel(t, t) - 2 * kernel(s, t)


def graph_from(path, device, kind):
    with np.load(path, allow_pickle=False) as raw:
        if set(raw.files) != {"ids", "year", "x", "indptr", "indices"}:
            raise ValueError("unexpected graph fields (labels must be separate)")
        return raw["ids"], Graph(raw["x"], raw["indices"], raw["indptr"], device, kind)


def extract_source_labels(archive_path, ids, class_count):
    # CSV row offset is the global OGB node ID. Only selected rows are parsed.
    if not len(ids) or np.any(np.diff(ids) <= 0):
        raise ValueError("expected sorted unique nonempty source IDs")
    labels = []
    next_id = 0
    with ZipFile(archive_path) as archive:
        matches = [name for name in archive.namelist()
                   if name.endswith("/raw/node-label.csv.gz")]
        if len(matches) != 1:
            raise ValueError("expected exactly one raw node-label CSV")
        with archive.open(matches[0]) as entry, gzip.GzipFile(fileobj=entry) as zipped:
            with io.BufferedReader(zipped) as lines:
                for i, line in enumerate(lines):
                    if i == ids[next_id]:
                        labels.append(int(line.strip()))
                        next_id += 1
                        if next_id == len(ids):
                            break
    y = np.asarray(labels, dtype=np.int64)
    if not len(ids) or len(y) != len(ids) or y.min() < 0 or y.max() >= class_count:
        raise ValueError("source label shape or range mismatch")
    return y


def split_source(y, cfg):
    rng = np.random.default_rng(cfg["split_seed"])
    train, val = [], []
    for label in range(cfg["classes"]):
        ids = rng.permutation(np.flatnonzero(y == label))
        n = len(ids)
        count = min(n - 1, max(1, math.floor(cfg["source_validation_fraction"] * n))) if n >= 2 else 0
        val.extend(ids[:count])
        train.extend(ids[count:])
    if not train or not val:
        raise ValueError("empty source train or validation split")
    return np.asarray(sorted(train)), np.asarray(sorted(val))


def macro40(y, pred, n):
    mat = torch.bincount(n*y + pred, minlength=n*n).reshape(n, n).float()
    denom = mat.sum(0) + mat.sum(1)
    return (2 * mat.diag() / denom.clamp_min(1)).mean().item()


def tensor_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_hash(state):
    import hashlib
    h = hashlib.sha256()
    for name, value in state.items():
        h.update(name.encode("ascii"))
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def train_one(row, cfg, inputs, out, device, smoke):
    model = row["model"]
    source = row["source"]
    tp, ac, ds = cfg["training"], cfg["alignment"], cfg["dataset"]
    seed = int(row["seed"])
    kind = model.split("_")[0]
    sampled = row["mode"] == "sampled"
    if sampled and kind != "sage":
        raise ValueError("sampling requires GraphSAGE")
    ids, g = graph_from(inputs / "graphs" / f"{source}.npz", device, kind)
    src_dir = inputs / "source_labels"
    with np.load(src_dir / f"{source}.npz", allow_pickle=False) as data:
        if not np.array_equal(data["ids"], ids):
            raise ValueError("source labels do not match graph IDs")
        y_cpu = data["labels"]
    train_idx, val_idx = split_source(y_cpu, ds)
    y, train, val = (torch.as_tensor(a, dtype=torch.long, device=device)
                     for a in (y_cpu, train_idx, val_idx))
    target = row["adapt_target"]
    if bool(target) != (model in {"sage_mmd", "sage_dann"}) or target == source:
        raise ValueError("invalid source/adaptation target combination")
    seed_all(seed)
    net = Backbone(kind, tp).to(device)
    init_hash = state_hash(tensor_state(net))
    head = None
    if model == "sage_dann":
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 2000)
            a, b, c = ac["dann"]["head"]
            head = nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Linear(b, c))
        head = head.to(device)
    opt = torch.optim.Adam(list(net.parameters()) + (list(head.parameters()) if head else []),
                           lr=tp["lr"], weight_decay=tp["weight_decay"])
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sg = st = None
    if sampled:
        from sampling import SampleGraph
        sg = SampleGraph(inputs / "graphs" / f"{source}.npz", device)
        fanout = [int(k) for k in row["fanout"].split(":")]
        rng_src = np.random.default_rng(seed + 3000)
        rng_tgt = np.random.default_rng(seed + 4000)
        rng_batches = np.random.default_rng(seed + 5000)
    if target:
        if sampled:
            st = SampleGraph(inputs / "graphs" / f"{target}.npz", device)
        else:
            _, gt = graph_from(inputs / "graphs" / f"{target}.npz", device, kind)
            m = min(ac["nodes_per_domain_max"], len(train_idx), len(gt.x))
        rng = np.random.default_rng(seed + 1000)
    rows = []
    best, best_epoch = -float("inf"), 0
    best_file = out / "best.pt"
    cap = 3 if smoke else tp["max_epochs"]
    train_log = out / "train.csv"
    header = ("epoch", "steps", "loss_cls", "loss_align", "loss_total",
              "source_val_macro_f1_40", "epoch_s", "peak_alloc_mib", "sampled_edges")
    csv_rows(train_log, header, [])
    sync()
    start = time.perf_counter()
    for epoch in range(1, cap + 1):
        sync()
        step_time = time.perf_counter()
        net.train()
        sampled_edges, steps = 0, 0
        logged_loss = np.zeros(3)
        if sampled:
            order = rng_batches.permutation(train_idx)
            batch_size = cfg["optional_sampling"]["batch_size"]
            batches = [order[j:j+batch_size] for j in range(0, len(order), batch_size)]
        else:
            batches = [None]
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            if sampled:
                h, logits, n_edges = sg.encode(net, batch, fanout, rng_src)
                sampled_edges += n_edges
                truth = y[torch.as_tensor(batch, device=device)]
            else:
                hs = net.hidden(g)
                logits = net.classify(hs, g)[train]
                truth = y[train]
            cls = F.cross_entropy(logits, truth)
            align = torch.zeros_like(cls)
            total = cls
            if target:
                if sampled:
                    m = min(len(batch), len(st.x), ac["nodes_per_domain_max"])
                    selected = rng.choice(len(st.x), m, replace=False)
                    t, _, n_edges = st.encode(net, selected, fanout, rng_tgt, classify=False)
                    sampled_edges += n_edges
                    s = h if m == len(batch) else h[torch.as_tensor(
                        rng.choice(len(batch), m, replace=False), device=device)]
                else:
                    ht = net.hidden(gt)
                    si = torch.as_tensor(rng.choice(train_idx, m, replace=False), device=device)
                    ti = torch.as_tensor(rng.choice(len(gt.x), m, replace=False), device=device)
                    s, t = hs[si], ht[ti]
                if model == "sage_mmd":
                    align = mmd(s, t, ac["mmd"]["sigma"])
                    total = cls + float(row["lambda_mmd"]) * align
                else:
                    domain = torch.cat([torch.zeros(m, device=device), torch.ones(m, device=device)])
                    z = Reverse.apply(torch.cat([s, t]), float(row["grl"]))
                    align = F.binary_cross_entropy_with_logits(head(z).flatten(), domain)
                    total = cls + ac["dann"]["domain_bce_weight"] * align
            if not torch.isfinite(total):
                raise FloatingPointError(f"nonfinite objective at epoch {epoch}")
            total.backward()
            opt.step()
            steps += 1
            logged_loss += np.array([cls.item(), align.item(), total.item()]) * len(truth)
        net.eval()
        with torch.no_grad():
            f1 = macro40(y[val], net(g)[val].argmax(1), tp["num_classes"])
        if f1 > best:
            best, best_epoch = f1, epoch
            torch.save(tensor_state(net), best_file)
        sync()
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
        rows.append([epoch, steps, *(logged_loss / len(train_idx)), f1,
                     time.perf_counter() - step_time, peak, sampled_edges if sampled else None])
        with train_log.open("a", newline="", encoding="utf-8") as log:
            csv.writer(log).writerow(rows[-1])
        if epoch - best_epoch >= tp["patience"]:
            break
    sync()
    train_s = time.perf_counter() - start
    net.load_state_dict(torch.load(best_file, map_location=device, weights_only=True))
    net.eval()
    timings = {}
    with torch.no_grad():
        for eval_target in row["eval_targets"].split("|"):
            target_ids, target_g = graph_from(inputs / "graphs" / f"{eval_target}.npz",
                                               device, kind)
            pred = net(target_g).argmax(1).cpu().numpy()
            sync()
            samples = []
            for _ in range(5):
                t0 = time.perf_counter()
                net(target_g).argmax(1)
                sync()
                samples.append(time.perf_counter() - t0)
            timings[eval_target] = dict(n_target=len(pred), infer_ms=1000*np.median(samples))
            csv_rows(out / f"pred_{eval_target}.csv", ("node_id", "pred_class"),
                     zip(target_ids, pred))
            del target_g
    return dict(best_epoch=best_epoch, epochs_run=len(rows), steps=sum(r[1] for r in rows), train_s=train_s,
                peak_alloc_mib=peak, source_nodes_per_s=len(rows)*len(train_idx)/train_s,
                n_source_train=len(train_idx), n_source_val=len(val_idx),
                initial_backbone_sha256=init_hash,
                best_checkpoint_sha256=sha256(best_file),
                split_train_global_ids_sha256=__import__("hashlib").sha256(ids[train_idx].tobytes()).hexdigest(),
                split_valid_global_ids_sha256=__import__("hashlib").sha256(ids[val_idx].tobytes()).hexdigest(),
                median_epoch_s=float(np.median([r[6] for r in rows])),
                memory_includes_graph_and_model=True,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__,
                python=platform.python_version(), timings=timings, smoke=smoke,
                source_only_label_path=str(src_dir / f"{source}.npz"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, default=Path("protocol.json"))
    p.add_argument("--runs", type=Path, default=Path("runs.csv"))
    p.add_argument("--inputs", type=Path, default=Path("prepared"))
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("source-labels")
    s.add_argument("source", choices=["A", "B"])
    s.add_argument("archive", type=Path)
    s = sub.add_parser("smoke")
    s.add_argument("run_id")
    s.add_argument("--output", type=Path, default=Path("smoke"))
    s.add_argument("--device", default="cuda")
    args = p.parse_args()
    cfg = json.loads(args.protocol.read_text(encoding="utf-8"))
    if args.command == "source-labels":
        if args.source != "A":
            p.error("E0 opens only source A; opening B requires the formal freeze workflow")
        dst = args.inputs / "source_labels"
        dst.mkdir(exist_ok=True)
        dst = dst / f"{args.source}.npz"
        if dst.exists():
            raise FileExistsError(dst)
        path = args.inputs / "graphs" / f"{args.source}.npz"
        with np.load(path, allow_pickle=False) as g:
            ids = g["ids"]
        source_y = extract_source_labels(args.archive, ids, cfg["dataset"]["classes"])
        np.savez(dst, ids=ids, labels=source_y)
        print(dst, sha256(dst))
        return
    with args.runs.open(newline="", encoding="utf-8") as file:
        rows = {row["run_id"]: row for row in csv.DictReader(file)}
    row = rows[args.run_id]
    if row["phase"] != "main" or row["seed"] != "42" or row["source"] != "A" or "C" not in row["eval_targets"].split("|"):
        p.error("E0 selects only the five A-C seed=42 main models")
    row = {**row, "eval_targets": "C"}
    out = args.output / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(row=row, code_sha256=sha256(__file__), protocol_sha256=sha256(args.protocol),
                data_audit_sha256=sha256(args.inputs / "audit" / "checks.json"))
    (out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    try:
        status = train_one(row, cfg, args.inputs, out, torch.device(args.device), smoke=True)
    except Exception as error:
        (out / "status.json").write_text(json.dumps(dict(status="failed", error=str(error))) + "\n")
        raise
    status["status"] = "ok"
    (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(args.run_id, json.dumps(status))


if __name__ == "__main__":
    main()
