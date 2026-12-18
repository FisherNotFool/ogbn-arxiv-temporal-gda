"""Extend the original full-graph protocol; never read target labels."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path("core").resolve()))
from audit import sha256
from formal import load_json, manifest, one, stamp, status, write_json


def run(original, root):
    inputs = original / "prepared"
    original_root = original / "experiment"
    base = original_root / "freeze.json"
    prior = json.loads(load_json(base))
    cfg_path = original_root / "protocol.json"
    cfg = json.loads(load_json(cfg_path))
    config = Path("protocol.json")
    supplement = json.loads(load_json(config))
    rows = [r for r in manifest(original_root / "runs.csv") if r["mode"] == "full"]
    assert len(rows) == supplement["e4_full_runs"]
    for file in ("protocol.json", "runs.csv"):
        if sha256(original_root / file) != prior["hashes"][file]:
            raise ValueError(f"original manifest changed: {file}")
    for file in Path("core").glob("*.py"):
        if sha256(file) != prior["hashes"][file.name]:
            raise ValueError(f"non-original core file: {file}")
    for key, hash_value in prior["hashes"].items():
        if key.startswith("prepared/") and sha256(original / key) != hash_value:
            raise ValueError(f"original graph or audit changed: {key}")
    cfg["training"].update(supplement["training_overrides"])
    root.mkdir(parents=True, exist_ok=True)
    freeze = root / "freeze.json"
    record = dict(original_freeze_sha256=sha256(base), addon_protocol_sha256=sha256(config),
                  runner_sha256=sha256(__file__), params=cfg["training"],
                  run_ids=[r["run_id"] for r in rows], finished_objective_seen=False,
                  gpu_determinism="original runtime defaults, not bitwise guaranteed")
    if not freeze.exists():
        write_json(freeze, record)
    elif json.loads(load_json(freeze)) != record:
        raise ValueError("supplementary freeze changed")
    device = torch.device("cuda")
    old_runs = original_root / "runs"
    for domain in ("A", "B"):
        if domain == "B" and not (root / "source_a_seal.json").exists():
            write_json(root / "source_a_seal.json", {
                r["run_id"]: sha256(root / "runs" / r["run_id"] / "status.json")
                for r in rows if r["source"] == "A"})
        for row in (r for r in rows if r["source"] == domain):
            one(root, row, cfg, inputs, device)
            key = row["run_id"]
            a, b = status(root / "runs" / key), status(old_runs / key)
            for k in ("initial_backbone_sha256", "split_train_global_ids_sha256",
                      "split_valid_global_ids_sha256", "source_labels_sha256"):
                if a[k] != b[k]:
                    raise ValueError(f"original vs E4 provenance mismatch: {key}/{k}")
    predictions = {}
    states = {}
    for row in rows:
        key = row["run_id"]
        p = root / "runs" / key
        r = status(p)
        if r["status"] != "ok":
            raise ValueError(f"missing run {key}")
        states[key] = sha256(p / "status.json")
        for dom, h in r["predictions_sha256"].items():
            f = p / f"pred_{dom}.csv"
            if sha256(f) != h:
                raise ValueError(f"prediction changed: {f}")
            predictions[str(f.relative_to(root))] = h
    if len(predictions) != 51:
        raise ValueError("E4 score count mismatch")
    write_json(root / "seal.json", dict(time=stamp(), predictions=predictions, states=states))
    print("E4 SEALED", len(states), len(predictions), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, default=Path.home() / "gda-arxiv")
    p.add_argument("--output", type=Path, default=Path("E4"))
    args = p.parse_args()
    run(args.original, args.output)
