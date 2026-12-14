# %%
"""
Do the two corpora have the same textual features?

    python src/feature_check.py

Uses the FEATURES map in data/de/config.py and data/dk/config.py (shared name -> column).
  1. availability table: which features exist in which corpus, coverage, median per corpus
  2. Spearman correlations among the shared features, side by side, plus how similar the two
     correlation structures are (correlation of the two matrices' upper triangles)

Outputs: results/feature_check.csv, results/feature_check.tex, figs/feature_correlations_de_dk.pdf
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import ROOT, load_config, load_corpus  # noqa: E402

CORPORA = ["de", "dk"]
cfgs = {c: load_config(c) for c in CORPORA}
data = {c: cfgs[c].text_sample(load_corpus(cfgs[c])) for c in CORPORA}
for c in CORPORA:
    print(f"{c}: {len(data[c])} texts with features")

# %%
# ---------------------------------------------------------------- 1. AVAILABILITY

keys = list(cfgs["de"].FEATURES)
assert keys == list(cfgs["dk"].FEATURES), "FEATURES keys must be the same (and in the same order) in both configs"

rows = []
for k in keys:
    row = {"feature": k}
    for c in CORPORA:
        col = cfgs[c].FEATURES[k]
        has = col is not None and col in data[c].columns
        row[f"{c}_column"] = col if has else ""
        row[f"{c}_coverage"] = data[c][col].notna().mean() if has else np.nan
        row[f"{c}_median"] = data[c][col].median() if has else np.nan
    row["shared"] = bool(row["de_column"]) and bool(row["dk_column"])
    rows.append(row)
avail = pd.DataFrame(rows)
print(avail.round(3).to_string(index=False))
shared = avail.loc[avail["shared"], "feature"].tolist()
only = {c: avail.loc[(avail[f"{c}_column"] != "") & ~avail["shared"], "feature"].tolist() for c in CORPORA}
print(f"\nshared: {len(shared)} | only DE: {only['de']} | only DK: {only['dk']}")

RESULTS = ROOT / "results"
avail.to_csv(RESULTS / "feature_check.csv", index=False)
tex = avail.assign(**{f"{c}_column": avail[f"{c}_column"].replace("", "--") for c in CORPORA})
(RESULTS / "feature_check.tex").write_text(
    tex[["feature", "de_column", "dk_column", "de_median", "dk_median"]].to_latex(
        index=False, float_format="%.3f", na_rep="--",
        caption="Textual features in the German (DE) and Danish (DK) corpora: column per corpus and "
                "median value (readability: Flesch for DE, LIX for DK, so medians are not comparable).",
        label="tab:feature_check"))

# %%
# ---------------------------------------------------------------- 2. CORRELATION STRUCTURE

def shared_frame(c):
    """Shared features under their shared names, oriented the same way in both corpora."""
    X = data[c][[cfgs[c].FEATURES[k] for k in shared]].set_axis(shared, axis=1)
    for k, sign in getattr(cfgs[c], "FEATURE_SIGN", {}).items():
        X[k] = sign * X[k]
    return X


corr = {c: shared_frame(c).corr(method="spearman") for c in CORPORA}
iu = np.triu_indices(len(shared), k=1)
similarity = np.corrcoef(corr["de"].values[iu], corr["dk"].values[iu])[0, 1]
diff = (corr["de"] - corr["dk"]).abs()
largest = diff.where(np.triu(np.ones(diff.shape, dtype=bool), k=1)).stack().sort_values(ascending=False)
print(f"\nsimilarity of the correlation structures (r between upper triangles): {similarity:.2f}")
print("largest differences:")
for (a, b), v in largest.head(8).items():
    print(f"  {a} x {b}: DE {corr['de'].at[a, b]:+.2f}, DK {corr['dk'].at[a, b]:+.2f}")

fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
mask = np.triu(np.ones((len(shared), len(shared)), dtype=bool))
for ax, c in zip(axes, CORPORA):
    sns.heatmap(corr[c], mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, cbar=c == "dk", ax=ax,
                xticklabels=shared, yticklabels=shared if c == "de" else False)
    ax.set_title(f"{c.upper()} (n = {len(data[c])} texts)")
    ax.tick_params(labelsize=7)
fig.suptitle(f"Spearman correlations of the {len(shared)} shared features; "
             f"similarity of the two structures r = {similarity:.2f}", fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / "figs" / "feature_correlations_de_dk.pdf", bbox_inches="tight")
plt.show()
