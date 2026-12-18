"""Frozen manifest execution. The evaluator opens held-out labels separately."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from audit import sha256
from train import extract_source_labels, split_source, train_one


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_json(path):
    return Path(path).read_text(encoding="utf-8")


def status(path):
    return json.loads(load_json(path / "status.json"))


def manifest(path="runs.csv"):
    with Path(path).open(newline="", encoding="utf-8") as file:
        result = list(csv.DictReader(file))
    ids = {r["run_id"]: r for r in result}
    if len(ids) != len(result) or len(ids) != 54:
        raise ValueError("unexpected manifest size or duplicate training IDs")
    for row in result:
        if row["paired_baseline_id"]:
            pair = ids[row["paired_baseline_id"]]
            assert pair["model"] == "sage" and not pair["adapt_target"]
            assert all(pair[k] == row[k] for k in ("source", "seed", "fanout", "mode"))
            assert row["adapt_target"] in pair["eval_targets"].split("|")
    return result


def freeze(root, inputs):
    checks = inputs / "audit/checks.json"
    sources = ["protocol.json", "runs.csv", "audit.py", "train.py", "sampling.py",
               "formal.py", "score.py", "test_e0.py", "test_formal.py",
               "server_e0.sh", "server_all.sh", "download_ranges.py"]
    hashes = {p: sha256(p) for p in sources}
    hashes[str(checks)] = sha256(checks)
    for key, expected in json.loads(load_json(checks))["graph_sha256"].items():
        path = inputs / "graphs" / f"{key}.npz"
        hashes[str(path)] = sha256(path)
        if hashes[str(path)] != expected:
            raise ValueError(f"input graph changed: {key}")
    path = root / "freeze.json"
    if path.exists():
        if json.loads(load_json(path))["hashes"] != hashes:
            raise ValueError("frozen protocol, code or inputs changed; use a separate run directory")
    else:
        root.mkdir(parents=True, exist_ok=True)
        write_json(path, dict(hashes=hashes, frozen_at=stamp(), includes_sampling=True,
                              formal_runs=54, expected_target_scores=63))


def source_labels(inputs, archive, source, cfg, root):
    path = inputs / "source_labels" / f"{source}.npz"
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with np.load(inputs / "graphs" / f"{source}.npz", allow_pickle=False) as data:
        ids = data["ids"]
    y = extract_source_labels(archive, ids, cfg["dataset"]["classes"])
    np.savez(path, ids=ids, labels=y)
    print("opened source", source, stamp(), sha256(path), flush=True)


def one(root, row, cfg, inputs, device, replay=False):
    main_path = root / ("replay" if replay else "runs") / row["run_id"]
    if main_path.exists():
        if status(main_path)["status"] == "ok":
            return
        raise RuntimeError(f"failed attempt exists at {main_path}; preserve it before retrying")
    main_path.mkdir(parents=True)
    predictions = row["eval_targets"].split("|")
    if replay:
        row = {**row, "eval_targets": "C"}
        predictions = ["C"]
    provenance = dict(row=row, started_at=stamp(), replay=replay,
                      freeze_sha256=sha256(root / "freeze.json"),
                      source_labels_sha256=sha256(inputs / "source_labels" / f"{row['source']}.npz"))
    write_json(main_path / "config.json", provenance)
    record = dict(status="running", **provenance)
    write_json(main_path / "status.json", record)
    print("START", row["run_id"], "replay" if replay else "formal", stamp(), flush=True)
    try:
        free, _ = torch.cuda.mem_get_info(device)
        if free < 12 * 2**30:
            raise RuntimeError(f"GPU only has {free / 2**20:.0f} MiB free")
        record.update(train_one(row, cfg, inputs, main_path, device, smoke=False))
        record["predictions_sha256"] = {
            key: sha256(main_path / f"pred_{key}.csv") for key in predictions
        }
        record.update(status="ok", finished_at=stamp())
    except Exception as error:
        record.update(status="failed", finished_at=stamp(), error=repr(error))
        raise
    finally:
        write_json(main_path / "status.json", record)
        torch.cuda.empty_cache()
    print("OK", row["run_id"], "replay" if replay else "formal",
          record["epochs_run"], round(record["train_s"], 1), flush=True)


def run(args, cfg, rows):
    freeze(args.output, args.inputs)
    check = json.loads(load_json(args.inputs / "audit/checks.json"))
    if sha256(args.archive) != check["archive_sha256"]:
        raise ValueError("archive changed after audit")
    if check["high_isolation"] and not (args.output / "deviations.md").is_file():
        raise ValueError("review high isolation before starting")
    device = torch.device(args.device)
    root = args.output
    if (root / "prediction_freeze.json").is_file():
        print("predictions already frozen; training not reopened")
        return
    for source in ("A", "B"):
        if source == "B":
            # B is an unlabeled target in A->B. Open its source labels only
            # after every A checkpoint and prediction has been frozen.
            a = [r for r in rows if r["source"] == "A"]
            sealed = {}
            for row in a:
                path = root / "runs" / row["run_id"]
                record = status(path)
                if record["status"] != "ok":
                    raise ValueError("A task is not complete")
                sealed[row["run_id"]] = sha256(path / "status.json")
            seal = root / "freeze_source_A.json"
            if seal.exists() and json.loads(load_json(seal))["records"] != sealed:
                raise ValueError("A records differ from source freeze")
            if not seal.exists():
                write_json(seal, dict(records=sealed, frozen_at=stamp()))
        source_labels(args.inputs, args.archive, source, cfg, root)
        for phase in ("main", "sensitivity", "sampling"):
            for row in rows:
                if row["source"] == source and row["phase"] == phase:
                    if row["paired_baseline_id"]:
                        base = root / "runs" / row["paired_baseline_id"]
                        if status(base)["status"] != "ok":
                            raise ValueError("paired baseline not completed first")
                    one(root, row, cfg, args.inputs, device)
    for run_id in ("A_sage_full_s42", "AC_sage_mmd_full_s42"):
        subprocess.run([sys.executable, __file__, "--output", str(root), "--inputs",
                        str(args.inputs), "--device", args.device, "replay", run_id], check=True)
    hashes = {}
    for row in rows:
        work = root / "runs" / row["run_id"]
        record = status(work)
        if record["status"] != "ok":
            raise ValueError("incomplete run")
        for k, expected in record["predictions_sha256"].items():
            path = work / f"pred_{k}.csv"
            if sha256(path) != expected:
                raise ValueError(f"changed prediction file: {path}")
            hashes[str(path.relative_to(root))] = expected
    if len(hashes) != 63:
        raise ValueError(f"wrong number of predictions: {len(hashes)}")
    write_json(root / "prediction_freeze.json", dict(frozen_at=stamp(), hashes=hashes,
                                                   run_freeze_sha256=sha256(root / "freeze.json")))
    print("PREDICTIONS FROZEN", len(hashes), stamp(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("experiment"))
    p.add_argument("--inputs", type=Path, default=Path("prepared"))
    p.add_argument("--archive", type=Path, default=Path("data/arxiv.zip"))
    p.add_argument("--device", default="cuda")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("run")
    r = sub.add_parser("replay")
    r.add_argument("run_id", choices=("A_sage_full_s42", "AC_sage_mmd_full_s42"))
    args = p.parse_args()
    cfg = json.loads(load_json(Path("protocol.json")))
    rows = manifest()
    if args.command == "run":
        run(args, cfg, rows)
    else:
        row = next(row for row in rows if row["run_id"] == args.run_id)
        one(args.output, row, cfg, args.inputs, torch.device(args.device), replay=True)


if __name__ == "__main__":
    main()
