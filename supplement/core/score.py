"""Verify frozen predictions, then score with OGB labels and export results."""

import csv
import json
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from audit import csv_rows, read_raw, sha256
from formal import load_json, manifest, status, write_json
from train import split_source


def read_confusion(file, ids, labels, k):
    p = pd.read_csv(file, dtype={"node_id": np.int64, "pred_class": np.int64}).sort_values("node_id")
    if not np.array_equal(ids, p.node_id.to_numpy()):
        raise ValueError(f"prediction IDs do not match exactly: {file}")
    pred = p.pred_class.to_numpy()
    if pred.min() < 0 or pred.max() >= k:
        raise ValueError(f"prediction outside label set: {file}")
    mat = np.bincount(k*labels + pred, minlength=k*k).reshape(k, k)
    return pred, mat


def calc_metrics(mat):
    tp = mat.diagonal()
    support, predicted = mat.sum(1), mat.sum(0)
    f1 = 2*tp / np.maximum(support + predicted, 1)
    acc = tp.sum() / mat.sum()
    return dict(accuracy=acc, macro_f1_40=float(f1.mean()),
                macro_f1_supported=float(f1[support > 0].mean()),
                n_classes_supported=int(np.count_nonzero(support))), f1


def mean_sd(v):
    return v.mean(), v.std(ddof=1)


def plot_results(scores, paired, sensitivity, degrees, audit, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest.mkdir(exist_ok=False)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    def save(fig, name):
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(dest / f"{name}.{ext}", dpi=180)
        plt.close(fig)

    years = pd.read_csv(audit / "years.csv")
    edges = pd.read_csv(audit / "edges_3x3.csv", index_col=0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))
    a.bar(years.year, years.nodes, color="#26657b")
    a.set(xlabel="Publication year", ylabel="Papers")
    b.imshow(np.log1p(edges.values), cmap="Blues")
    for i in range(3):
        for j in range(3):
            value = edges.iloc[i, j]
            b.text(j, i, f"{value:,}", ha="center", va="center",
                   color="white" if value > 40000 else "black")
    b.set(xticks=range(3), yticks=range(3), xticklabels=edges.columns,
          yticklabels=edges.index, xlabel="Cited domain", ylabel="Citing domain")
    save(fig, "01_time_and_citations")

    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    main = paired[paired.phase == "main"]
    for i, ((source, target, model), group) in enumerate(main.groupby(["source", "target", "model"])):
        mean, sd = mean_sd(group.delta_pp)
        ax.errorbar(i, mean, yerr=sd, fmt="o", color="#26657b", capsize=4)
        ax.scatter(i + np.linspace(-0.1, 0.1, len(group)), group.delta_pp,
                   color="#ab4b37", s=12)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"{s} to {t}\n{m.split('_')[-1].upper()}"
                        for s, t, m in main.groupby(["source", "target", "model"]).groups])
    ax.axhline(0, linestyle="--", color="0.5", lw=1)
    ax.set(ylabel="Macro-F1 gain (pp)")
    save(fig, "02_paired_gain")

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    grouped = sensitivity.groupby("lambda_mmd").macro_f1_40.agg(["mean", "std"])
    ax.errorbar(range(len(grouped)), grouped["mean"], yerr=grouped["std"],
                marker="o", color="#26657b", capsize=4)
    ax.set(xticks=range(len(grouped)), xticklabels=[f"{x:g}" for x in grouped.index],
           xlabel="MMD weight", ylabel="Macro-F1 (40 labels)")
    save(fig, "03_mmd_sensitivity")

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    vals = degrees.groupby(["model", "group"]).accuracy.agg(["mean", "std"]).reset_index()
    order = ["mlp", "gcn", "sage", "sage_mmd", "sage_dann"]
    for offset, group, color in [(-.19, "isolated", "#ab4b37"), (.19, "connected", "#26657b")]:
        view = vals[vals.group == group].set_index("model").reindex(order)
        ax.bar(np.arange(5)+offset, view["mean"], width=.34, yerr=view["std"],
               label=group, color=color)
    ax.set(xticks=range(5), xticklabels=order, ylabel="Accuracy")
    ax.legend()
    save(fig, "04_degree_groups")


def run():
    root, inputs = Path("experiment"), Path("prepared")
    rows = manifest()
    cfg = json.loads(load_json("protocol.json"))
    k = cfg["dataset"]["classes"]
    seal = json.loads(load_json(root / "prediction_freeze.json"))
    if sha256(root / "freeze.json") != seal["run_freeze_sha256"]:
        raise ValueError("freeze hash mismatch")
    frozen = json.loads(load_json(root / "freeze.json"))
    for path, expected in frozen["hashes"].items():
        if sha256(path) != expected:
            raise ValueError(f"frozen code or inputs changed: {path}")
    if len(seal["hashes"]) != 63:
        raise ValueError("missing predictions")
    if any(sha256(root / p) != h for p, h in seal["hashes"].items()):
        raise ValueError("mismatched prediction hashes")
    records = {r["run_id"]: status(root / "runs" / r["run_id"]) for r in rows}
    source_a = json.loads(load_json(root / "freeze_source_A.json"))["records"]
    if sorted(source_a) != sorted(r["run_id"] for r in rows if r["source"] == "A"):
        raise ValueError("wrong source A snapshot")
    for key, expected in source_a.items():
        if sha256(root / "runs" / key / "status.json") != expected:
            raise ValueError(f"source A snapshot changed: {key}")
    for row in rows:
        r = records[row["run_id"]]
        if r["status"] != "ok" or r["row"] != row or r["smoke"]:
            raise ValueError(f"unexpected run configuration: {row}")
        if row["paired_baseline_id"]:
            b = records[row["paired_baseline_id"]]
            for field in ("initial_backbone_sha256", "split_train_global_ids_sha256",
                          "split_valid_global_ids_sha256"):
                if r[field] != b[field]:
                    raise ValueError(f"pair mismatch: {field}, {row}")
    archive = Path("data/arxiv.zip")
    if sha256(archive) != json.loads(load_json(inputs / "audit/checks.json"))["archive_sha256"]:
        raise ValueError("archive changed")
    # No target labels are opened until the complete prediction freeze passes.
    labels, = read_raw(archive, [("node-label", np.int64)])
    if labels.shape != (cfg["dataset"]["reference_raw_nodes"], 1):
        raise ValueError(f"label shape mismatch: {labels.shape}")
    labels = labels[:, 0]
    if labels.min() != 0 or labels.max() != k-1:
        raise ValueError("label range mismatch")
    dest = root / "evaluation"
    dest.mkdir(exist_ok=False)
    (dest / "confusion").mkdir()
    graphs = {}
    label_stats, counts, source_seen = [], {}, {}
    for dom in cfg["dataset"]["year_domains"]:
        with np.load(inputs / "graphs" / f"{dom}.npz", allow_pickle=False) as d:
            ids, indptr, indices = d["ids"], d["indptr"], d["indices"]
        y = labels[ids]
        degrees = np.diff(indptr)
        graphs[dom] = ids, y, degrees
        counts[dom] = np.bincount(y, minlength=k)
        equal = (np.repeat(y, degrees) == y[indices]).mean()
        if dom in ("A", "B"):
            train, _ = split_source(y, cfg["dataset"])
            source_seen[dom] = np.unique(y[train])
        label_stats.append([dom, np.count_nonzero(counts[dom]), equal, *counts[dom]])
    csv_rows(dest / "label_domains.csv", ["domain", "classes_supported", "edge_homophily",
                                          *[f"class_{i}" for i in range(k)]], label_stats)
    csv_rows(dest / "label_shift.csv", ["source", "target", "label_js", "target_unseen_fraction"],
             [(a, b, jensenshannon(counts[a], counts[b], base=2)**2,
               (~np.isin(graphs[b][1], source_seen[a])).mean()) for a, b in combinations(graphs, 2)])

    entries, classes, group_entries = [], [], []
    for row in rows:
        key = row["run_id"]
        record = records[key]
        for target in row["eval_targets"].split("|"):
            ids, y, degree = graphs[target]
            pred, mat = read_confusion(root / "runs" / key / f"pred_{target}.csv", ids, y, k)
            result, f1 = calc_metrics(mat)
            if not np.isclose(result["accuracy"], (pred == y).mean()):
                raise AssertionError("confusion matrix accuracy reconciliation failed")
            entries.append(dict(run_id=key, target=target, phase=row["phase"], source=row["source"],
                                model=row["model"], seed=int(row["seed"]), mode=row["mode"],
                                fanout=row["fanout"], lambda_mmd=float(row["lambda_mmd"]),
                                grl=float(row["grl"]), n_target=len(ids), **result,
                                **{field: record[field] for field in [
                                    "best_epoch", "epochs_run", "steps", "train_s", "peak_alloc_mib",
                                    "source_nodes_per_s", "median_epoch_s"]},
                                infer_ms=record["timings"][target]["infer_ms"],
                                infer_nodes_per_s=1000*len(ids)/record["timings"][target]["infer_ms"],
                                status="ok"))
            csv_rows(dest / "confusion" / f"{key}_{target}.csv", ["actual", *range(k)],
                     [[i, *v] for i, v in enumerate(mat)])
            for c in range(k):
                classes.append([key, target, c, mat[c].sum(), mat[:, c].sum(),
                                mat[c, c] / max(mat[:, c].sum(), 1),
                                mat[c, c] / max(mat[c].sum(), 1), f1[c]])
            if row["source"] == "A" and target == "C" and row["phase"] == "main":
                for group, mask in [("isolated", degree == 0), ("connected", degree > 0)]:
                    group_entries.append(dict(run_id=key, model=row["model"], seed=int(row["seed"]),
                                              group=group, n=int(mask.sum()),
                                              accuracy=float((y[mask] == pred[mask]).mean())
                                              if mask.any() else float("nan")))
    csv_rows(dest / "class_metrics.csv", ["run_id", "target", "class", "support", "predicted",
                                          "precision", "recall", "f1"], classes)
    scores = pd.DataFrame(entries)
    if len(scores) != 63 or scores.duplicated(["run_id", "target"]).any():
        raise ValueError("unique score count mismatch")
    lookup = scores.set_index(["run_id", "target"])
    pair_entries = []
    for row in rows:
        key, base, target = row["run_id"], row["paired_baseline_id"], row["adapt_target"]
        if base:
            r, b = lookup.loc[(key, target)], lookup.loc[(base, target)]
            pair_entries.append(dict(run_id=key, baseline_id=base, source=row["source"],
                                     target=target, seed=r.seed, phase=r.phase, model=r.model,
                                     mode=r["mode"], fanout=r.fanout, lambda_mmd=r.lambda_mmd,
                                     grl=r.grl, macro_f1_40=r.macro_f1_40,
                                     baseline_macro_f1_40=b.macro_f1_40,
                                     delta_pp=100*(r.macro_f1_40 - b.macro_f1_40)))
    paired = pd.DataFrame(pair_entries)
    if len(paired) != 30:
        raise ValueError("paired score count mismatch")
    group_columns = ["phase", "source", "target", "model", "mode", "fanout", "lambda_mmd", "grl"]
    agg = scores.groupby(group_columns).agg(
        n_seeds=("seed", "nunique"),
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        macro_f1_40_mean=("macro_f1_40", "mean"), macro_f1_40_sd=("macro_f1_40", "std"),
        train_s_mean=("train_s", "mean"), peak_alloc_mib_max=("peak_alloc_mib", "max"),
        infer_ms_mean=("infer_ms", "mean")).reset_index()
    if not (agg.n_seeds == 3).all():
        raise ValueError("seed coverage mismatch")
    delta = paired.groupby(group_columns).delta_pp.agg(
        delta_pp_mean="mean", delta_pp_sd="std", n_negative=lambda x: (x < 0).sum()).reset_index()
    summary = agg.merge(delta, on=group_columns, how="left")
    sensitivity = scores[(scores.source == "A") & (scores.target == "C")
                         & ((scores.model == "sage_mmd") | (scores.model == "sage"))
                         & (scores["mode"] == "full")].copy()
    if len(sensitivity) != 12:
        raise ValueError("sensitivity coverage mismatch")
    degrees = pd.DataFrame(group_entries)
    group_base = degrees[degrees.model == "sage"].set_index(["seed", "group"]).accuracy
    degrees["delta_accuracy_pp"] = [100*(a-group_base.loc[(s, g)]) for a, s, g
                                    in zip(degrees.accuracy, degrees.seed, degrees.group)]
    for name, frame in [("scores", scores), ("paired", paired), ("summary", summary),
                        ("sensitivity", sensitivity), ("degree_groups", degrees)]:
        frame.to_csv(dest / f"{name}.csv", index=False)
    replay_checks = []
    for key in ("A_sage_full_s42", "AC_sage_mmd_full_s42"):
        a, b = root / "runs" / key, root / "replay" / key
        original, replicate = status(a), status(b)
        ids, y, _ = graphs["C"]
        _, old = read_confusion(a / "pred_C.csv", ids, y, k)
        _, new = read_confusion(b / "pred_C.csv", ids, y, k)
        init_match = original["initial_backbone_sha256"] == replicate["initial_backbone_sha256"]
        split_match = all(original[x] == replicate[x] for x in (
            "split_train_global_ids_sha256", "split_valid_global_ids_sha256"))
        la, lb = [pd.read_csv(d / "train.csv").loss_total.to_numpy() for d in (a,b)]
        replay_checks.append(dict(run_id=key, same_initialization=init_match, same_split=split_match,
                                  same_pred=sha256(a / "pred_C.csv") == sha256(b / "pred_C.csv"),
                                  max_loss_abs_diff=float(np.max(np.abs(la-lb)))
                                  if la.shape == lb.shape else None,
                                  original_macro_f1=calc_metrics(old)[0]["macro_f1_40"],
                                  replay_macro_f1=calc_metrics(new)[0]["macro_f1_40"]))
        if not init_match or not split_match:
            raise ValueError("replay initialization/split mismatch")
    write_json(dest / "replay_checks.json", replay_checks)
    shutil.copytree(inputs / "audit", root / "audit", dirs_exist_ok=True)
    plot_results(scores, paired, sensitivity, degrees, root / "audit", root / "figures")
    write_json(root / "complete.json", dict(
        trained=54, target_scores=len(scores), pairs=len(paired), replays=2,
        scores_sha256=sha256(dest / "scores.csv"), summary_sha256=sha256(dest / "summary.csv"),
        primary_comparison=summary[(summary.phase == "main") & (summary.source == "A")
                                   & (summary.target == "C") & (summary.model == "sage_mmd")][
                                       ["delta_pp_mean", "delta_pp_sd", "n_negative"]].iloc[0].to_dict()))
    print("SCORE COMPLETE", len(scores), "scores,", len(paired), "pairs", flush=True)


if __name__ == "__main__":
    run()
