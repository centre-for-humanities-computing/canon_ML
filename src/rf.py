"""
Random-forest classification shared by src/canon_sweep.py and src/classify.py: same model, same
author-grouped cross-validation, same permutation importance in both.
"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from corpus import ROOT

SEED = 421
RF = dict(max_features="sqrt", min_samples_leaf=100, class_weight="balanced_subsample", n_jobs=-1)
N_PERMUTATIONS = 20
GROUP_CORR = 0.7


def shared_features():
    """Features present in both corpora, as found by src/feature_check.py (run it first)."""
    check = pd.read_csv(ROOT / "results" / "feature_check.csv")
    return check.loc[check["shared"], "feature"].tolist()


def feature_matrix(df, cfg, names):
    """Columns of this corpus under the shared names."""
    return df[[cfg.FEATURES[k] for k in names]].set_axis(names, axis=1)


def make_model(n_trees):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=n_trees, random_state=SEED, **RF))


def cv_folds(X, y, groups, n_splits, repeats):
    """Repeated StratifiedGroupKFold: no author in both train and test."""
    for rep in range(repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED + rep)
        for tr, va in cv.split(X, y, groups):
            if len(set(y[va])) == 2:           # ROC-AUC needs both classes in the fold
                yield rep, tr, va


def feature_families(X, corr=GROUP_CORR):
    """Families of correlated features: average-linkage clustering on 1 - |Spearman rho|, cut at
    |rho| = corr. Returns {family name: [features]} (name = first feature (+ number of others))."""
    rho = X.corr(method="spearman").abs().fillna(0).to_numpy()
    dist = 1 - rho
    np.fill_diagonal(dist, 0)
    fam_id = fcluster(linkage(squareform(dist, checks=False), "average"), t=1 - corr, criterion="distance")
    fams = {}
    for f, i in zip(X.columns, fam_id):
        fams.setdefault(i, []).append(f)
    return {(c[0] if len(c) == 1 else f"{c[0]} (+{len(c) - 1})"): c for c in fams.values()}


def evaluate(X, y, groups, n_splits, repeats, n_trees, families=None):
    """Per-fold ROC-AUC / AP / F1; with families, also the drop in ROC-AUC when a feature (or a
    family, jointly) is shuffled in the test fold. Returns (metrics per fold, importance rows)."""
    rows, imp = [], []
    rng = np.random.default_rng(SEED)
    for rep, tr, va in cv_folds(X, y, groups, n_splits, repeats):
        m = make_model(n_trees).fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[va])[:, 1]
        auc = roc_auc_score(y[va], p)
        rows.append({"repeat": rep, "roc_auc": auc, "ap": average_precision_score(y[va], p),
                     "f1": f1_score(y[va], (p >= 0.5).astype(int), zero_division=0)})
        if families:
            for level, sets in [("feature", {f: [f] for f in X.columns}), ("family", families)]:
                for name, cols in sets.items():
                    drops = []
                    for _ in range(N_PERMUTATIONS):
                        Xp = X.iloc[va].copy()
                        Xp[cols] = Xp[cols].to_numpy()[rng.permutation(len(Xp))]
                        drops.append(auc - roc_auc_score(y[va], m.predict_proba(Xp)[:, 1]))
                    imp.append({"level": level, "name": name, "importance": np.mean(drops)})
    return pd.DataFrame(rows), pd.DataFrame(imp)


def summarize(res, imp, y):
    """One row of metrics (mean, SD over folds, baselines) and the importance summary."""
    p = y.mean()
    metrics = {"positive_share": p, "folds": len(res),
               "roc_auc": res["roc_auc"].mean(), "roc_auc_sd": res["roc_auc"].std(),
               "ap": res["ap"].mean(), "ap_sd": res["ap"].std(), "ap_baseline": p,
               "f1": res["f1"].mean(), "f1_sd": res["f1"].std(), "f1_coinflip": p / (p + 0.5)}
    summary = (imp.groupby(["level", "name"])["importance"].agg(["mean", "std", "min", "max"])
               .reset_index().sort_values(["level", "mean"], ascending=[True, False])) if len(imp) else imp
    return metrics, summary
