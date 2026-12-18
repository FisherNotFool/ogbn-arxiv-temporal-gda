"""Score sealed E4/E6 predictions, then produce E5/E7/E8 evidence."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("core").resolve()))
from audit import read_raw, sha256
from formal import load_json, manifest, status, write_json
from score import calc_metrics, read_confusion
from train import split_source


def verified(root, expectation):
    seal = json.loads(load_json(root / "seal.json"))
    if len(seal["predictions"]) != expectation:
        raise ValueError(f"wrong prediction count: {root}")
    for p, h in seal["predictions"].items():
        if sha256(root / p) != h:
            raise ValueError(f"changed predictions: {root / p}")
    for key, h in seal["states"].items():
        if sha256(root / "runs" / key / "status.json") != h:
            raise ValueError(f"changed run state: {key}")
    return seal


def ranges(values):
    labels = [f"{lo}-{hi-1}" if hi > lo+1 else str(lo)
              for lo, hi in zip(values, values[1:])]
    return list(zip(values, [*values[1:], np.inf], [*labels, f"{values[-1]}+"]))


def save(fig, folder, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=170)
    plt.close(fig)


def plots(tables, folder):
    folder.mkdir(exist_ok=False)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    traces, budget, e6, deg, freq = (tables[k] for k in ("traces", "budget_delta",
                                               "e6_summary", "degrees", "frequency"))
    colors = dict(mlp="#606870", gcn="#ba8b30", sage="#16778c",
                  sage_mmd="#b4553e", sage_dann="#70609c",
                  a2gnn_mmd="#946331", a2gnn_no_mmd="#567748")
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
    for ax, task in zip(axs, ("AB", "AC", "BC")):
        sub = traces[(traces.task == task) & (traces.stage == "E4") & (traces.phase == "main")]
        for model in ("sage", "sage_mmd", "sage_dann"):
            for i, (_, rows) in enumerate(sub[sub.model == model].groupby("seed")):
                rows = rows.sort_values("epoch")
                if rows.epoch.duplicated().any():
                    raise ValueError("convergence plot mixed distinct configurations")
                ax.plot(rows.epoch, 100*rows.source_val_macro_f1_40.cummax(),
                        color=colors[model], alpha=.65, label=model if i == 0 else None)
        ax.axvline(150, color=".4", ls="--", lw=1, label="Original cap")
        ax.set(xlabel="Epoch", title=f"{task[0]} to {task[1]}")
    axs[0].set_ylabel("Best source-val. Macro-F1 (%)")
    axs[-1].legend(frameon=False, fontsize=8)
    save(fig, folder, "E5_convergence")

    sub = budget[budget.phase == "main"]
    fig, ax = plt.subplots(figsize=(8, 3.7))
    for i, (_, row) in enumerate(sub.iterrows()):
        ax.plot([i-.13, i+.13], [row.delta_150_pp, row.delta_800_pp], color=".6", lw=1)
        ax.scatter(i-.13, row.delta_150_pp, color="#747474", label="150 cap" if i == 0 else None)
        ax.scatter(i+.13, row.delta_800_pp, color="#16778c", label="800 cap" if i == 0 else None)
    ax.set(xticks=range(len(sub)), xticklabels=[f"{t[0]} to {t[1]}\n{m.split('_')[1].upper()}"
                 for t, m in zip(sub.task, sub.model)], ylabel="Macro-F1 gain (pp)")
    ax.axhline(0, color=".6", ls="--", lw=1)
    ax.legend(frameon=False)
    save(fig, folder, "E4_budget_paired_gain")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, model in enumerate(("sage", "a2gnn_no_mmd", "a2gnn_mmd")):
        b = e6[e6.model == model].set_index("task").loc[["AB", "AC", "BC"]]
        ax.bar(np.arange(3)+.23*(i-1), b.macro_f1_40_mean*100, width=.21,
               yerr=b.macro_f1_40_sd*100, capsize=3, color=colors[model], label=model)
    ax.set(xticks=np.arange(3), xticklabels=["A to B", "A to C", "B to C"],
           ylabel="Macro-F1 (%)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, folder, "E6_graph_specific_baseline")

    fig, ax = plt.subplots(figsize=(8.5, 4.1))
    view = deg[(deg.task == "AC") & (deg.stage == "E4") & (deg.phase == "main")]
    for model, group in view.groupby("model", sort=False):
        v = group.groupby("degree_bin", sort=False).accuracy.mean()
        ax.plot(v.index, 100*v, marker="o", label=model, color=colors.get(model))
    ax.set(ylabel="Accuracy (%)", xlabel="Target graph degree")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    save(fig, folder, "E7_AC_degree_accuracy")

    fig, ax = plt.subplots(figsize=(8.5, 4.1))
    view = freq[(freq.task == "AC") & (freq.stage == "E4") &
                (freq.phase == "main") & (freq.basis == "source_train")]
    for model, group in view.groupby("model", sort=False):
        v = group.groupby("frequency_bin", sort=False).class_mean_f1.mean()
        ax.plot(v.index, 100*v, marker="o", label=model, color=colors.get(model))
    ax.set(ylabel="Mean within-bin class F1 (%)", xlabel="Source training examples per class")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    save(fig, folder, "E8_AC_long_tail")


def run(original):
    stage4, stage6 = Path("E4"), Path("E6")
    s4, s6 = verified(stage4, 51), verified(stage6, 18)
    p = json.loads(load_json("protocol.json"))
    old = original / "experiment"
    inputs = original / "prepared"
    archive = original / "data/arxiv.zip"
    cfg = json.loads(load_json(old / "protocol.json"))
    if sha256(archive) != json.loads(load_json(inputs / "audit/checks.json"))["archive_sha256"]:
        raise ValueError("data archive differs from original")
    prior = json.loads(load_json(old / "prediction_freeze.json"))["hashes"]
    # Held-out labels are opened only after both supplementary prediction seals pass.
    labels, = read_raw(archive, [("node-label", np.int64)])
    labels = labels.ravel()
    k = cfg["dataset"]["classes"]
    assert len(labels) == cfg["dataset"]["reference_raw_nodes"] and labels.min() == 0 and labels.max() == k-1
    graphs, support = {}, {}
    for dom in "ABC":
        with np.load(inputs / "graphs" / f"{dom}.npz", allow_pickle=False) as graph:
            ids, degree = graph["ids"], np.diff(graph["indptr"])
        y = labels[ids]
        graphs[dom] = ids, degree, y
        if dom != "C":
            tr, _ = split_source(y, cfg["dataset"])
            support[dom] = np.bincount(y[tr], minlength=k)

    audit, scores, drows, cls, bins, traces = [], [], [], [], [], []
    entries = []
    for r in manifest(old / "runs.csv"):
        if r["mode"] == "full":
            for stage, parent in (("V1", old), ("E4", stage4)):
                for t in r["eval_targets"].split("|"):
                    entries.append((stage, parent, r["run_id"], r["source"], t, r["model"],
                                    int(r["seed"]), r["phase"], float(r["lambda_mmd"])))
    for key in s6["states"]:
        r = status(stage6 / "runs" / key)
        entries.append(("E6", stage6, key, r["source"], r["target"], r["model"],
                        r["seed"], "main", r["gamma"]))
    for stage, parent, key, s, t, model, seed, phase, weight in entries:
        out = parent / "runs" / key
        record = status(out)
        file = out / f"pred_{t}.csv"
        if stage == "V1" and sha256(file) != prior[str(file.relative_to(old))]:
            raise ValueError(f"original prediction changed: {file}")
        ids, degree, y = graphs[t]
        pred, mat = read_confusion(file, ids, y, k)
        metrics, f1 = calc_metrics(mat)
        idx = dict(stage=stage, phase=phase, run_id=key, task=s+t, model=model,
                   seed=seed, alignment_weight=weight)
        scores.append(dict(**idx, **metrics, epochs=record["epochs_run"], best_epoch=record["best_epoch"],
                           train_s=record["train_s"], steps=record["steps"],
                           peak_alloc_mib=record["peak_alloc_mib"]))
        log = pd.read_csv(out / "train.csv")
        best_f = log.source_val_macro_f1_40.max()
        assert int(log[log.source_val_macro_f1_40 == best_f].epoch.iloc[0]) == record["best_epoch"]
        audit.append(dict(**idx, epochs=record["epochs_run"], best_epoch=record["best_epoch"],
                          best_source_val=best_f, best_source_val_by_150=
                          log[log.epoch <= 150].source_val_macro_f1_40.max()))
        traces.append(log.assign(**idx))
        if phase != "main":
            continue
        for lo, hi, label in ranges(p["e7_target_degree_bins"]):
            mask = (degree >= lo) & (degree < hi)
            sub = np.bincount(k*y[mask]+pred[mask], minlength=k*k).reshape(k,k)
            drows.append(dict(**idx, degree_bin=label, nodes=int(mask.sum()), **calc_metrics(sub)[0]))
        support_t, count_pred = mat.sum(1), mat.sum(0)
        for c in range(k):
            cls.append(dict(**idx, class_id=c, source_train_count=support[s][c],
                            target_count=support_t[c], predicted=count_pred[c],
                            tp=mat[c,c], f1=f1[c]))
        for basis, arr, thresholds in (("source_train", support[s], p["e8_source_train_count_bins"]),
                                        ("target", support_t, p["e8_target_count_bins"])):
            for lo, hi, label in ranges(thresholds):
                hit = (arr >= lo) & (arr < hi)
                bins.append(dict(**idx, basis=basis, frequency_bin=label, classes=int(hit.sum()),
                                 target_nodes=int(support_t[hit].sum()),
                                 zero_prediction_classes=int(np.sum(count_pred[hit] == 0)),
                                 class_mean_f1=float(f1[hit].mean()) if hit.any() else None))
    scores, degrees, frequency = map(pd.DataFrame, (scores, drows, bins))
    assert len(scores) == 120 and not scores.duplicated(["stage", "run_id", "task"]).any()
    sage = scores[scores.model == "sage"].set_index(["stage", "task", "seed"]).macro_f1_40
    e6base = scores[scores.model == "a2gnn_no_mmd"].set_index(["task","seed"]).macro_f1_40
    pairs = []
    for r in scores[scores.model.isin(["sage_mmd", "sage_dann", "a2gnn_mmd"])].itertuples():
        if r.stage == "E6":
            comps = [("a2gnn_no_mmd", e6base.loc[(r.task,r.seed)]),
                     ("sage", sage.loc[("E4",r.task,r.seed)])]
        else:
            comps = [("sage", sage.loc[(r.stage,r.task,r.seed)])]
        for name, baseline in comps:
            pairs.append(dict(stage=r.stage, task=r.task, seed=r.seed, phase=r.phase, model=r.model,
                              alignment_weight=r.alignment_weight, baseline=name,
                              delta_pp=100*(r.macro_f1_40-baseline)))
    paired = pd.DataFrame(pairs)
    groups = ["phase", "task", "model", "alignment_weight"]
    summary = paired.groupby(["stage", "baseline", *groups]).delta_pp.agg(
        n="size", delta_pp_mean="mean", delta_pp_sd="std",
        n_negative=lambda v: (v < 0).sum()).reset_index()
    assert (summary.n == 3).all()
    budget = summary[summary.stage == "V1"][[*groups, "delta_pp_mean"]].rename(
        columns={"delta_pp_mean": "delta_150_pp"}).merge(
        summary[summary.stage == "E4"][[*groups, "delta_pp_mean"]].rename(
        columns={"delta_pp_mean": "delta_800_pp"}), on=groups, validate="one_to_one")
    budget["change_in_delta_pp"] = budget.delta_800_pp - budget.delta_150_pp
    budget_scores = scores[scores.stage == "V1"][["run_id","task","macro_f1_40","accuracy"]].merge(
        scores[scores.stage == "E4"][["run_id","task","macro_f1_40","accuracy"]],
        on=["run_id","task"], validate="one_to_one", suffixes=("_150","_800"))
    budget_scores["change_macro_f1_pp"] = 100*(budget_scores.macro_f1_40_800-budget_scores.macro_f1_40_150)
    budget_scores["change_accuracy_pp"] = 100*(budget_scores.accuracy_800-budget_scores.accuracy_150)
    e6sum = scores[(scores.stage == "E6") | ((scores.stage == "E4") & (scores.model == "sage"))]
    def agg(df):
        return df.groupby(["stage", *groups]).agg(
            n=("seed", "size"), macro_f1_40_mean=("macro_f1_40", "mean"),
            macro_f1_40_sd=("macro_f1_40", "std"), accuracy_mean=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std")).reset_index()
    frequency_summary = frequency.groupby(
        ["stage","phase","task","model","basis","frequency_bin"], sort=False).agg(
        classes=("classes","first"), target_nodes=("target_nodes","first"),
        class_mean_f1=("class_mean_f1","mean"), class_f1_sd=("class_mean_f1","std"),
        unpredicted_class_count_mean=("zero_prediction_classes","mean")).reset_index()
    degrees_summary = degrees.groupby(
        ["stage","phase","task","model","degree_bin"], sort=False).agg(
        nodes=("nodes","first"), accuracy_mean=("accuracy","mean"), accuracy_sd=("accuracy","std"),
        macro_f1_present_mean=("macro_f1_supported","mean")).reset_index()
    tables = dict(scores=scores, score_summary=agg(scores), convergence=pd.DataFrame(audit),
                  traces=pd.concat(traces, ignore_index=True), budget_delta=budget,
                  budget_scores=budget_scores, paired=paired, paired_summary=summary,
                  e6_summary=agg(e6sum), degrees=degrees, degrees_summary=degrees_summary,
                  classes=pd.DataFrame(cls), frequency=frequency, frequency_summary=frequency_summary)
    out = Path("evaluation")
    out.mkdir(exist_ok=False)
    for key, table in tables.items():
        table.to_csv(out / f"{key}.csv", index=False)
    plots(tables, Path("figures"))
    write_json(Path("complete.json"), dict(
        e4_runs=len(s4["states"]), e4_predictions=len(s4["predictions"]),
        e6_runs=len(s6["states"]), e6_predictions=len(s6["predictions"]),
        paired_scores=len(paired),
        evaluation_csv_hashes={f.name: sha256(f) for f in out.glob("*.csv")}))
    print("E4-E8 COMPLETE", flush=True)


if __name__ == "__main__":
    run(Path.home() / "gda-arxiv")
