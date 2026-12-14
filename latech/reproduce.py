"""Evaluate both models on frozen author partitions from the shared exports."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

HERE = Path(__file__).resolve().parent
INFO = json.loads((HERE / "inputs.json").read_text())
TARGETS = INFO["targets"]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def load(lang, cutoff):
    path = HERE.parent / "results" / lang / f"corpus_{lang}.csv"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == INFO[lang], f"{lang}: changed export or row order")
    d = pd.read_csv(path)
    require(d[INFO["features"] + ["year", "author_id"]].notna().all().all(), "missing value")
    require(d[TARGETS].isin([0, 1]).all().all(), "invalid target")
    require(d.groupby("author_id")[TARGETS].nunique().eq(1).all().all(), "mixed author labels")
    require(d.canon_distilled.eq(d.n_proxies >= cutoff).all(), "wrong cutoff")
    return d


def partitions(lang, d, target):
    lines = (HERE / f"{lang}.txt").read_text().splitlines()
    require(len(lines) == 5 * len(TARGETS), "invalid repeat count")
    for r in range(5):
        line = lines[5 * TARGETS.index(target) + r]
        require(len(line) == len(d) and set(line) == set("01234"), "invalid folds")
        ids = np.array(list(line), dtype=int)
        for j in range(5):
            a, b = np.flatnonzero(ids != j), np.flatnonzero(ids == j)
            groups = d.author_id.values
            require(set(groups[a]).isdisjoint(groups[b]), "author leakage")
            require(d[target].iloc[b].nunique() == 2, "single class")
            yield r, j, a, b


def run(args):
    rf, lr, overlap = [], [], []
    for lang, cutoff in [("de", 20), ("dk", 8)]:
        d = load(lang, cutoff)
        authors = d.drop_duplicates("author_id")
        high = authors[authors.canon_distilled == 1]
        overlap.append([lang, len(high), high[TARGETS[:3]].all(axis=1).sum()])
        style = d[INFO["features"]]
        for target in TARGETS:
            y = d[target].values
            for r, j, a, b in partitions(lang, d, target):
                key = [lang, target, r, j]
                if not args.quick or (r, j) == (0, 0):
                    # Mirror src/rf.py on the complete 27-feature tables.
                    m = RandomForestClassifier(n_estimators=600, random_state=421,
                        class_weight="balanced_subsample", min_samples_leaf=100,
                        max_features="sqrt", n_jobs=args.jobs)
                    p = m.fit(style.values[a], y[a]).predict_proba(style.values[b])[:, 1]
                    rf.append(key + [roc_auc_score(y[b], p), average_precision_score(y[b], p),
                                     f1_score(y[b], p >= .5, zero_division=0)])
                for name, x in [("year", d[["year"]]), ("style", style), ("both", style.join(d.year))]:
                    m = make_pipeline(StandardScaler(), LogisticRegression(
                        class_weight="balanced", max_iter=2000))
                    p = m.fit(x.iloc[a], y[a]).predict_proba(x.iloc[b])[:, 1]
                    z = pd.DataFrame(dict(y=y[b], p=p)).groupby(d.author_id.values[b]).mean()
                    lr.append(key + [name, roc_auc_score(y[b], p), roc_auc_score(z.y, z.p)])
    out = HERE / ("quick" if args.quick else "output")
    out.mkdir(exist_ok=True)
    pd.DataFrame(overlap, columns=["lang", "high", "all_three"]).to_csv(out/"overlap.csv", index=False)
    for name, rows, cols, keys in [
        ("forests", rf, "auc ap f1", ["lang", "target"]),
        ("checks", lr, "text author", ["lang", "target", "predictors"])]:
        fields = ["lang", "target", "repeat", "fold"] + keys[2:]
        table = pd.DataFrame(rows, columns=fields + cols.split())
        table.to_csv(out/f"{name}.csv", index=False)
        table.groupby(keys)[cols.split()].agg(["mean", "std"]).to_csv(out/f"{name}_summary.csv")
        expected = pd.read_csv(HERE / f"reference_{name}.csv")
        if args.quick and name == "forests":
            expected = expected.query("repeat == 0 and fold == 0")
        pd.testing.assert_frame_equal(table.reset_index(drop=True), expected.reset_index(drop=True),
                                      atol=1e-8, rtol=1e-8)
    print(f"Matched {len(rf)} forest fits and {len(lr)} logistic fits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--quick", action="store_true")
    run(parser.parse_args())
