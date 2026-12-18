"""Read the OGB archive and construct label-free induced graphs."""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import jensenshannon


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_rows(path, header, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def read_raw(path, names):
    with ZipFile(path) as archive:
        for name, dtype in names:
            matches = [entry for entry in archive.namelist()
                       if entry.endswith(f"/raw/{name}.csv.gz")]
            if len(matches) != 1:
                raise ValueError(f"expected one raw/{name}.csv.gz: {matches}")
            with archive.open(matches[0]) as entry:
                yield pd.read_csv(entry, compression="gzip", header=None,
                                  dtype=dtype).to_numpy()


def partition(year, ranges):
    domain = np.full(len(year), -1, dtype=np.int8)
    for i, (key, limits) in enumerate(ranges.items()):
        hit = (year >= limits.get("min_inclusive", 0))
        hit &= (year <= limits.get("max_inclusive", 9999))
        if np.any(domain[hit] != -1) or not hit.any():
            raise ValueError(f"overlapping or empty domain: {key}")
        domain[hit] = i
    if np.any(domain == -1):
        raise ValueError("year outside all domains")
    return domain


def induced_graph(domain, edges, i):
    ids = np.flatnonzero(domain == i)
    lookup = np.full(len(domain), -1, dtype=np.int64)
    lookup[ids] = np.arange(len(ids))
    hit = (domain[edges[:, 0]] == i) & (domain[edges[:, 1]] == i)
    src, dst = lookup[edges[hit]].T
    keep = src != dst
    src, dst = src[keep], dst[keep]
    n = len(ids)
    graph = sparse.coo_matrix(
        (np.ones(2 * len(src), dtype=np.float32),
         (np.r_[src, dst], np.r_[dst, src])), shape=(n, n)
    ).tocsr()
    graph.data.fill(1)
    if graph.nnz % 2 or (graph != graph.T).nnz or graph.diagonal().any():
        raise AssertionError("induced graph is not simple undirected")
    return ids, graph


def run(args):
    t0 = time.monotonic()
    cfg = json.loads(args.protocol.read_text(encoding="utf-8"))["dataset"]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "graphs").mkdir()
    (out / "audit").mkdir()
    x, year, edges = read_raw(args.archive, [
        ("node-feat", np.float32), ("node_year", np.int32), ("edge", np.int64)
    ])
    n, e = cfg["reference_raw_nodes"], cfg["reference_raw_directed_edges"]
    if x.shape != (n, cfg["features"]) or year.shape != (n, 1) or edges.shape != (e, 2):
        raise ValueError(f"unexpected dataset shapes: {x.shape}, {year.shape}, {edges.shape}")
    year = year[:, 0]
    if not np.isfinite(x).all() or year.min() < 1900 or year.max() > 2026:
        raise ValueError("nonfinite features or unexpected year")
    if edges.min() < 0 or edges.max() >= n:
        raise ValueError("edge endpoint out of range")
    ranges = cfg["year_domains"]
    domain = partition(year, ranges)
    keys = list(ranges)
    edge_counts = np.bincount(
        domain[edges[:, 0]].astype(int) * len(keys) + domain[edges[:, 1]],
        minlength=len(keys)**2,
    ).reshape(len(keys), -1)
    if edge_counts.sum() != e:
        raise AssertionError("raw edge counts do not match")
    audit = out / "audit"
    csv_rows(audit / "edges_3x3.csv", ("citing", *keys),
             [[key, *row.tolist()] for key, row in zip(keys, edge_counts)])
    csv_rows(audit / "years.csv", ("year", "nodes"), sorted(Counter(year).items()))
    bins = [0, 1, 2, 4, 8, 16, 32, 64, np.inf]
    stats, means, histograms = [], {}, {}
    for i, key in enumerate(keys):
        ids, g = induced_graph(domain, edges, i)
        if not g.nnz:
            raise ValueError(f"no edges in domain {key}")
        deg = np.diff(g.indptr)
        _, cc = connected_components(g, directed=False)
        out_degree = edge_counts[i].sum()
        x_i = x[ids]
        means[key] = x_i.astype(np.float64).mean(axis=0)
        histograms[key] = np.histogram(deg, bins)[0]
        stats.append([key, len(ids), int(year[ids].min()), int(year[ids].max()),
                      int(edge_counts[i, i]), g.nnz // 2, g.nnz,
                      float(edge_counts[i, i] / out_degree) if out_degree else None,
                      deg.mean(), np.median(deg), np.percentile(deg, 95),
                      (deg == 0).sum(), (deg == 0).mean(),
                      np.bincount(cc).max() / len(ids)])
        np.savez(out / "graphs" / f"{key}.npz", ids=ids, year=year[ids], x=x_i,
                 indptr=g.indptr, indices=g.indices)
    csv_rows(audit / "domains.csv",
             ("domain", "nodes", "min_year", "max_year", "raw_internal_edges",
              "undirected_edges", "stored_edges", "out_edge_retention", "degree_mean",
              "degree_median", "degree_p95", "isolates", "isolate_fraction", "lcc_fraction"),
             stats)
    shifts = []
    for a, b in combinations(keys, 2):
        denom = np.linalg.norm(means[a]) * np.linalg.norm(means[b])
        shifts.append([a, b, 1 - np.clip(np.dot(means[a], means[b]) / denom, -1, 1)
                       if denom else None, jensenshannon(histograms[a], histograms[b],
                                                        base=2)**2])
    csv_rows(audit / "shifts.csv", ("source", "target", "centroid_cosine_distance",
                                   "degree_js_divergence"), shifts)
    checks = dict(
        source_url="https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip",
        archive_sha256=sha256(args.archive), protocol_sha256=sha256(args.protocol),
        raw_nodes=n, raw_edges=e, label_file_opened=False,
        high_isolation=[row[0] for row in stats if row[12] > 0.5],
        graph_sha256={key: sha256(out / "graphs" / f"{key}.npz") for key in keys},
        audit_seconds=round(time.monotonic() - t0, 3),
    )
    (audit / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("protocol", type=Path)
    p.add_argument("output", type=Path)
    run(p.parse_args())
