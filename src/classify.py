# %%
"""
Which canon can the textual features predict? One random forest per canon target, same model and
author-grouped CV as the threshold sweep (src/rf.py):

    CORPUS=de python src/classify.py
    CORPUS=dk python src/classify.py

Targets (per author, mapped to all their texts):
  - the canon groups in cfg.GROUPS (e.g. education, scholarly, public): listed by at least k items
    of the group (count items as in the canon count: near-duplicates merged, continuous proxies
    1 at or above the author mean)
  - the distilled canon: n_proxies >= the best threshold from src/canon_sweep.py (run it first)

Per target: ROC-AUC / AP / F1 over N_REPEATS x N_SPLITS StratifiedGroupKFold (grouped by author),
permutation importance per feature and per feature family (families as in the sweep).

Outputs: results/<corpus>/classify_metrics.csv (+ .tex), classify_importance.csv,
classify_target_overlap.csv; figs/<corpus>/classify_importance.pdf
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import ROOT, canon_count, group_targets, load_config, load_corpus  # noqa: E402
from rf import evaluate, feature_families, feature_matrix, shared_features, summarize  # noqa: E402

cfg = load_config()
FIGS = ROOT / "figs" / cfg.CORPUS
RESULTS = ROOT / "results" / cfg.CORPUS

N_SPLITS, N_REPEATS, N_TREES = 5, 5, 600

# %%
# ---------------------------------------------------------------- TARGETS

full = load_corpus(cfg)
df, _ = canon_count(full, cfg)
targets, members = group_targets(full, cfg)
best_n = int(pd.read_csv(RESULTS / "final_metrics.csv")["n"].iloc[0])
DISTILLED = f"distilled (n ≥ {best_n})"
targets[DISTILLED] = (df.groupby(cfg.AUTHOR_COL)["n_proxies"].first() >= best_n).astype(int)

df = cfg.text_sample(df).reset_index(drop=True)
df = df.join(targets, on=cfg.AUTHOR_COL)
authors = df.drop_duplicates(cfg.AUTHOR_COL)
SHARED = shared_features()
X = feature_matrix(df, cfg, SHARED)
groups = df[cfg.AUTHOR_COL].to_numpy()
print(f"{cfg.CORPUS}: {len(df)} texts, {len(authors)} authors, {len(SHARED)} shared features")
for t in targets:
    rule = f"{len(members[t])} items, >= {cfg.GROUPS[t][1]}" if t in members else "canon count"
    print(f"  {t:22s} {authors[t].sum():4d} authors, {df[t].mean():.1%} of texts  ({rule})")

# how much do the targets overlap? (authors; phi and number positive in both)
phi = authors[list(targets)].corr()
both = authors[list(targets)].T.dot(authors[list(targets)])
overlap = pd.concat({"phi": phi, "authors_in_both": both}, axis=1)
overlap.to_csv(RESULTS / "classify_target_overlap.csv")
print("\nauthor-level phi between targets:\n" + phi.round(2).to_string())

# %%
# ---------------------------------------------------------------- CLASSIFY

families = feature_families(X)
rows, imps = [], []
for t in targets:
    y = df[t].to_numpy()
    res, imp = evaluate(X, y, groups, N_SPLITS, N_REPEATS, N_TREES, families=families)
    metrics, summary = summarize(res, imp, y)
    rows.append({"target": t, "canon_authors": int(authors[t].sum()), **metrics})
    imps.append(summary.assign(target=t))
    print(f"{t:22s} ROC-AUC {metrics['roc_auc']:.3f} ± {metrics['roc_auc_sd']:.3f}, "
          f"AP {metrics['ap']:.3f} (baseline {metrics['ap_baseline']:.3f})")

metrics = pd.DataFrame(rows)
importance = pd.concat(imps, ignore_index=True)
metrics.to_csv(RESULTS / "classify_metrics.csv", index=False)
importance.to_csv(RESULTS / "classify_importance.csv", index=False)

tex = metrics.assign(
    **{"ROC-AUC": metrics.apply(lambda r: f"{r.roc_auc:.2f} ({r.roc_auc_sd:.2f})", axis=1),
       "AP (baseline)": metrics.apply(lambda r: f"{r.ap:.2f} ({r.ap_baseline:.2f})", axis=1),
       "F1": metrics.apply(lambda r: f"{r.f1:.2f} ({r.f1_sd:.2f})", axis=1),
       "Canon authors": metrics["canon_authors"],
       "Texts (%)": (100 * metrics["positive_share"]).round(1)})
(RESULTS / "classify_metrics.tex").write_text(
    tex[["target", "Canon authors", "Texts (%)", "ROC-AUC", "AP (baseline)", "F1"]].to_latex(
        index=False, caption=f"{cfg.CORPUS.upper()}: random forest per canon target "
                             f"({N_REPEATS}x{N_SPLITS}-fold CV grouped by author; mean (SD) over folds).",
        label=f"tab:classify_{cfg.CORPUS}"))

# %%
# ---------------------------------------------------------------- FIGURE: family importance per target

fam = importance[importance["level"] == "family"].pivot(index="name", columns="target", values="mean")
fam = fam[list(targets)].loc[lambda d: d.max(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(1.6 * len(targets) + 3, 0.35 * len(fam) + 1.5))
lim = np.abs(fam.to_numpy()).max()
sns.heatmap(fam, cmap="RdBu_r", center=0, vmin=-lim, vmax=lim, annot=True, fmt=".3f",
            annot_kws={"fontsize": 7}, cbar_kws={"label": "drop in ROC-AUC when shuffled"}, ax=ax)
ax.set_xlabel(""); ax.set_ylabel("")
ax.set_xticklabels([f"{t}\nAUC {m:.2f}" for t, m in zip(metrics["target"], metrics["roc_auc"])], fontsize=8)
ax.tick_params(axis="y", labelsize=8)
ax.set_title(f"{cfg.CORPUS.upper()}: feature-family importance per canon target", fontsize=10)
fig.tight_layout(); fig.savefig(FIGS / "classify_importance.pdf", bbox_inches="tight"); plt.show()
