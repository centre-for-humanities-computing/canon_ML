# %%
"""
Distilled canon: an author is canonical if at least n canon proxies list them. Which n gives
the best random-forest classification from the textual features? Same procedure for both corpora:

    CORPUS=de python src/canon_sweep.py
    CORPUS=dk python src/canon_sweep.py

  1. canon count per author (src/corpus.py: near-duplicate lists merged, continuous proxies
     count 1 at or above the author mean, COUNT_EXCLUDE left out)
  2. sweep n = 1, 2, ... while at least MIN_POS_AUTHORS authors are canonical: random forest,
     SWEEP_REPEATS x SWEEP_SPLITS author-grouped CV; best n = highest mean ROC-AUC
  3. final model at the best n (FINAL_REPEATS x N_SPLITS CV): metrics, permutation importance per
     feature and per family of correlated features (|rho| >= GROUP_CORR, shuffled jointly)

Features: the ones both corpora share (results/feature_check.csv from src/feature_check.py),
so DE and DK are comparable.
Outputs: results/<corpus>/sweep.csv, final_metrics.csv, importance.csv, feature_groups.csv;
figs/<corpus>/sweep.pdf, importance.pdf
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import ROOT, canon_count, load_config, load_corpus  # noqa: E402
from rf import evaluate, feature_families, feature_matrix, shared_features, summarize  # noqa: E402

cfg = load_config()
FIGS = ROOT / "figs" / cfg.CORPUS
RESULTS = ROOT / "results" / cfg.CORPUS
for folder in (FIGS, RESULTS):
    folder.mkdir(parents=True, exist_ok=True)

MIN_POS_AUTHORS = 30
SWEEP_SPLITS, SWEEP_REPEATS, SWEEP_TREES = 5, 5, 300
N_SPLITS, FINAL_REPEATS, FINAL_TREES = 5, 5, 600

# %%
# ---------------------------------------------------------------- DATA

df, items = canon_count(load_corpus(cfg), cfg)
df = cfg.text_sample(df).reset_index(drop=True)
SHARED = shared_features()
X = feature_matrix(df, cfg, SHARED)
groups = df[cfg.AUTHOR_COL].to_numpy()
print(f"{cfg.CORPUS}: {len(df)} texts, {df[cfg.AUTHOR_COL].nunique()} authors, {len(items)} count items, "
      f"{len(SHARED)} shared features")


# %%
# ---------------------------------------------------------------- SWEEP

pos_authors = {n: df.loc[df["n_proxies"] >= n, cfg.AUTHOR_COL].nunique() for n in range(1, len(items) + 1)}
thresholds = [n for n, a in pos_authors.items() if a >= MIN_POS_AUTHORS]
rows = []
for n in thresholds:
    y = (df["n_proxies"] >= n).astype(int).to_numpy()
    res, _ = evaluate(X, y, groups, SWEEP_SPLITS, SWEEP_REPEATS, SWEEP_TREES)
    by_rep = res.groupby("repeat")["roc_auc"].mean()
    rows.append({"n": n, "canon_authors": pos_authors[n], "positive_share": y.mean(),
                 "roc_auc": res["roc_auc"].mean(), "roc_auc_repeat_sd": by_rep.std(),
                 "ap": res["ap"].mean(), "f1": res["f1"].mean()})
    print(f"n = {n:2d}: {pos_authors[n]:3d} canon authors, ROC-AUC {rows[-1]['roc_auc']:.3f}")
sweep = pd.DataFrame(rows)
BEST = int(sweep.loc[sweep["roc_auc"].idxmax(), "n"])
sweep.to_csv(RESULTS / "sweep.csv", index=False)
print(f"best n = {BEST}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(sweep["n"], sweep["roc_auc"], "o-", color="black", ms=3,
        label=f"ROC-AUC (mean, {SWEEP_REPEATS}x{SWEEP_SPLITS}-fold CV)")
ax.fill_between(sweep["n"], sweep["roc_auc"] - sweep["roc_auc_repeat_sd"],
                sweep["roc_auc"] + sweep["roc_auc_repeat_sd"], color="black", alpha=0.15, label="± SD across repeats")
ax.axvline(BEST, color="red", ls="--", lw=1, label=f"best threshold ({BEST})")
ax2 = ax.twinx()
ax2.plot(sweep["n"], sweep["positive_share"], ":", color="grey", label="positive share of texts")
ax2.set_ylim(0, 1); ax2.set_ylabel("positive share of texts", color="grey")
ax.set_xlabel("$n$ proxies"); ax.set_ylabel("ROC-AUC")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
ax.set_title(f"{cfg.CORPUS.upper()}: canon threshold sweep", fontsize=10)
fig.tight_layout(); fig.savefig(FIGS / "sweep.pdf", bbox_inches="tight"); plt.show()

# %%
# ---------------------------------------------------------------- FINAL MODEL + IMPORTANCE

families = feature_families(X)
pd.DataFrame([(k, f) for k, v in families.items() for f in v], columns=["family", "feature"]).to_csv(
    RESULTS / "feature_groups.csv", index=False)

y = (df["n_proxies"] >= BEST).astype(int).to_numpy()
res, imp = evaluate(X, y, groups, N_SPLITS, FINAL_REPEATS, FINAL_TREES, families=families)
metrics, summary = summarize(res, imp, y)
final = pd.DataFrame([{"n": BEST, "canon_authors": pos_authors[BEST], **metrics}])
final.to_csv(RESULTS / "final_metrics.csv", index=False)
summary.to_csv(RESULTS / "importance.csv", index=False)
print(final.round(3).to_string(index=False))
print(summary[summary["level"] == "family"].round(4).to_string(index=False))

fam = summary[summary["level"] == "family"].sort_values("mean")
fig, ax = plt.subplots(figsize=(8, 0.35 * len(fam) + 1))
ax.errorbar(fam["mean"], range(len(fam)), xerr=fam["std"], fmt="o", color="black", ecolor="grey", capsize=2)
ax.axvline(0, color="black", lw=0.8, ls=":")
ax.set_yticks(range(len(fam)), fam["name"], fontsize=8)
ax.set_xlabel("drop in ROC-AUC when shuffled (mean ± SD over folds)")
ax.set_title(f"{cfg.CORPUS.upper()}: feature families, canon n ≥ {BEST}", fontsize=10)
fig.tight_layout(); fig.savefig(FIGS / "importance.pdf", bbox_inches="tight"); plt.show()
