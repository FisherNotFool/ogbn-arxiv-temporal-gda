"""Offline checks of stored evidence. No dependencies or model deserialization."""
import hashlib
import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V1 = ROOT / "initial/experiment"
SUP = ROOT / "supplement"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def runs(base, expected_runs, expected_preds, predictions, states=None):
    files = sorted((base / "runs").glob("*/status.json"))
    if len(files) != expected_runs or len(predictions) != expected_preds:
        raise ValueError(f"Incomplete stage: {base}")
    found = {}
    for path in files:
        data = read(path)
        if data["status"] != "ok":
            raise ValueError(f"Failed run: {path}")
        if states is not None:
            check(path, states[path.parent.name])
            check(path.parent / "best.pt", data["best_checkpoint_sha256"])
        for target, sha in data["predictions_sha256"].items():
            pred = path.parent / f"pred_{target}.csv"
            check(pred, sha)
            found[pred.relative_to(base).as_posix()] = sha
    if found != predictions:
        raise ValueError(f"Prediction manifest mismatch: {base}")
    print(f"{base.name}: {len(files)} runs, {len(found)} predictions verified")


def main():
    first = read(V1 / "prediction_freeze.json")
    check(V1 / "freeze.json", first["run_freeze_sha256"])
    runs(V1, 54, 63, first["hashes"])
    for name, sha in read(V1 / "freeze_source_A.json")["records"].items():
        check(V1 / "runs" / name / "status.json", sha)
    for path in (V1 / "replay").glob("*/status.json"):
        for target, sha in read(path)["predictions_sha256"].items():
            check(path.parent / f"pred_{target}.csv", sha)
    for name in ("scores", "summary"):
        check(V1 / "evaluation" / f"{name}.csv", read(V1 / "complete.json")[name + "_sha256"])
    for stage, count, preds in [("E4", 42, 51), ("E6", 18, 18)]:
        seal = read(SUP / stage / "seal.json")
        if stage == "E4" and seal["predictions"] != read(SUP / "provenance/E4-seal.json")["predictions"]:
            raise ValueError("Published predictions differ from original seal")
        runs(SUP / stage, count, preds, seal["predictions"], seal["states"])
    for name, sha in read(SUP / "complete.json")["evaluation_csv_hashes"].items():
        check(SUP / "evaluation" / name, sha)
    with (SUP / "evaluation/scores.csv").open(encoding="utf-8", newline="") as f:
        scores = list(csv.DictReader(f))
    by_seed = {model: {int(r["seed"]): float(r["macro_f1_40"]) for r in scores
                       if r["stage"] == "E4" and r["phase"] == "main"
                       and r["task"] == "AC" and r["model"] == model}
               for model in ["sage", "sage_mmd"]}
    gaps = [(by_seed["sage_mmd"][s] - by_seed["sage"][s]) * 100 for s in (42, 43, 44)]
    print(f"E4 A->C paired MMD gain: {sum(gaps)/3:+.4f} pp")


if __name__ == "__main__":
    main()
