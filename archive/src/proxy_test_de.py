# %%
"""
Canon-proxy exploration, GERMAN corpus (data/de/sunset_metadata_*.csv): how do
the proxies relate to each other, and which latent "canon" dimensions are behind them?
(Danish corpus: src/proxy_test.py, same structure.)

  1. proxy prep (fill missing with 0, binary proxies as 0/1, continuous proxies
     left on their raw scale -- nothing is scaled), near-duplicate lists merged
  2. visualisations: histograms of the continuous proxies, proxy heatmap
  3. proxy diagnostics (Cronbach's alpha, item-total correlations, coverage)
  4. simple binary sum (used as a sanity check for the FA score)
  5. factor analysis: factor-count sweep, KMO/Bartlett, ML + promax fit,
     parallel analysis, bootstrapped loadings heatmap, factor correlation
  6. aggregates: reading-list / literary-history shares, Spearman heatmap with the
     undecided proxies (Wikipedia, Reclam), final teaching / scholarly group scores

Run cell by cell (# %%) or as a script. Figures -> figs/de/, LaTeX tables -> results/de/.
"""

import warnings
warnings.filterwarnings("ignore", message=".*force_all_finite.*", category=FutureWarning)

import sys
import time
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from factor_analyzer import FactorAnalyzer, calculate_bartlett_sphericity, calculate_kmo

from itertools import combinations
from scipy.stats import spearmanr
from scipy.stats import chi2 as chi2_dist   # "chi2" is used for Bartlett's statistic below

try:
    from IPython.display import display
except ImportError:          # plain `python` run
    display = print

CWD = Path(__file__).parent.parent.resolve() if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(CWD / "src"))
from factor_utils.factor_sweep import run_factor_sweep  # noqa: E402

# %%
# ---------------------------------------------------------------- CONFIG

CORPUS = "de"
CSV_PATH = CWD / "data" / "de" / "sunset_metadata_1116.csv"
AUTHOR_COL = "gnd"           # author id: dedup, author-level tests, diagnostics
AUTHOR_LABEL_COL = "auth_last"

FIGS = CWD / "figs" / CORPUS
RESULTS = CWD / "results" / CORPUS
for folder in (FIGS, RESULTS):
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 17
rng = np.random.default_rng(RANDOM_SEED)
ts = time.strftime("%Y%m%d")

# deduplication option (see get_deduplicated_df below)
USE_DEDUPLICATED_VECTORS = True
USED_WHAT = "deduplicated" if USE_DEDUPLICATED_VECTORS else "full"
ROW_UNIT = "authors" if USE_DEDUPLICATED_VECTORS else "titles"   # ~one row per author after dedup
LATEX_PATH = RESULTS / f"{ts}_proxy_tables_{USED_WHAT}.tex"
LATEX_PATH.write_text("")   # start fresh each run; save_latex_table() appends


def save_latex_table(table, path, caption, label):
    """Append one table (with caption/label) to the run's .tex file."""
    tex = table.to_latex(index=False, caption=caption, label=label, escape=True)
    with open(path, "a") as f:
        f.write(tex + "\n\n")
    print(f"appended table '{label}' to {path}")


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIGS / f"{USED_WHAT}_{name}.pdf", dpi=300, bbox_inches="tight")
    plt.show()



# %%
# ---------------------------------------------------------------- PROXY PREP

proxy_cols = [

 'wikipedia_word_count_wikipedia_de',
 #'wikipedia_word_count_wikipedia_en',
 'wikipedia_cross_mentions_de',
 #'wikipedia_cross_mentions_en',
 #'wikipedia_has_dedicated_author_page_de',
 #'wikipedia_has_dedicated_author_page_en',
 #'auth_wikipedia_work_mentioned_on_author_page',
 'auth_mention_LA Aachen 2018_readinglist',
 'auth_mention_Aachen 2017/18_readinglist',
 'auth_mention_Augsburg 2020_readinglist',
 'auth_mention_FU Berlin o.J._readinglist',
 'auth_mention_Bochum o.J._readinglist',
 'auth_mention_Braunschweig o.J._readinglist',
 'auth_mention_Dortmund o.J._readinglist',
 'auth_mention_Mannheim o.J._readinglist',
 'auth_mention_Eichstätt-Ingolstadt 2007_readinglist',
 'auth_mention_Frankfurt a.M. o.J._readinglist',
 'auth_mention_Gießen o.J._readinglist',
 'auth_mention_Göttingen o.J._readinglist',
 'auth_mention_Graz 2021_readinglist',
 'auth_mention_Heidelberg 2017_readinglist',
 'auth_mention_Hildesheim o.J._readinglist',
 'auth_mention_Innsbruck o.J._readinglist',
 'auth_mention_Innsbruck 2023_readinglist',
 'auth_mention_Jena 2018_readinglist',
 'auth_mention_Karlsruhe o.J._readinglist',
 'auth_mention_Koblenz o.J._readinglist',
 'auth_mention_Köln o.J._readinglist',
 'auth_mention_Lausanne o.J._readinglist',
 'auth_mention_Leipzig o.J._readinglist',
 'auth_mention_Lüneburg o.J._readinglist',
 'auth_mention_Luxemburg o.J._readinglist',
 'auth_mention_Magdeburg 2020_readinglist',
 'auth_mention_München o.J._readinglist',
 'auth_mention_Oldenburg 2020_readinglist',
 'auth_mention_Osnabrück o.J._readinglist',
 'auth_mention_Passau o.J._readinglist',
 'auth_mention_Potsdam 2022_readinglist',
 'auth_mention_Saarland 2007_readinglist',
 'auth_mention_Salzburg o.J._readinglist',
 'auth_mention_Stuttgart o.J._readinglist',
 'auth_mention_Stuttgart 2022_readinglist',
 'auth_mention_Trier o.J._readinglist',
 'auth_mention_Tübingen o.J._readinglist',
 'auth_mention_Wien o.J._readinglist',
 'auth_mention_Wuppertal 2015_readinglist',
 'auth_mention_Würzburg 2003/04_readinglist',
 'auth_mention_Würzburg 2019_readinglist',
 'auth_mention_Zürich 2013_readinglist',
# "auth_readinglist_percentage",
 #'title_on_readinglist',
 #'title_readinglist_count',
 'auth_mention_willems2014_nameregistry',
 'auth_mention_kremer_kilcher2015_nameregistry',
 'auth_mention_gnüg_möhrmann1999_nameregistry',
 'auth_mention_eke2005_nameregistry',
 'auth_mention_schmitz-emans2009_nameregistry',
 'auth_mention_willems2012a_nameregistry',
 'auth_mention_beutin_et_al2001_nameregistry',
 'auth_mention_willems2015_nameregistry',
 'auth_mention_bunzel2011_nameregistry',
 'auth_mention_fähnders2010_nameregistry',
 'auth_mention_rusterholz2007_nameregistry',
 'auth_mention_alt2011_nameregistry',
 'auth_mention_irsigler_orth2015_nameregistry',
 'auth_mention_willems2012b_nameregistry',
 'auth_mention_willems2012c_nameregistry',
 'auth_mention_buschmeier_kauffmann2010_nameregistry',
 'auth_mention_stoeckmann2011_nameregistry',
 'auth_mention_nusser1991_nameregistry',
 #'auth_mention_aust2000_nameregistry',
 'auth_mention_niefanger2012_nameregistry',
 'auth_mention_dörr2007_nameregistry',
 'auth_mention_baasner2006_nameregistry',
# "auth_registry_percentage",
 #'auth_registry_entry',
 #'auth_registry_count',
 #'title_reclam_current',
 #'title_reclam_marquardt',
 #'title_reclam_any',
 'auth_reclam_current',
 'auth_reclam_marquardt',
 #'auth_reclam_any',

]

# %%
# ---------------------------------------------------------------- LOAD

df = pd.read_csv(CSV_PATH)
df = df.drop(columns=[c for c in ["text"] if c in df.columns])
print(f"{len(df)} texts loaded from {CSV_PATH}")


# missing = not in the source, so 0 is the right fill
for col in proxy_cols:
    print(f"{col}: {df[col].isna().sum()} NaN, {(df[col] == 0).sum()} zeros")
df[proxy_cols] = df[proxy_cols].fillna(0)

std = df[proxy_cols].std()
print("Konstante Spalten:", std[std == 0].index.tolist())
print("NaN-Spalten:", df[proxy_cols].columns[df[proxy_cols].isna().any()].tolist())
print(df[proxy_cols].describe().T[["mean", "std", "min", "max"]])

# proxy types: auth_/title_ columns are 0/1, everything else is continuous
title_proxies = [c for c in proxy_cols if c.startswith("title_")]
auth_proxies = [c for c in proxy_cols if c.startswith("auth_")]
continuous_proxies = [c for c in proxy_cols if c.endswith("_percentage")]
binary_proxies = [c for c in title_proxies + auth_proxies if c not in continuous_proxies]
continuous_proxies += [c for c in proxy_cols
                       if c not in binary_proxies and c not in continuous_proxies]


# no scaling: binary proxies stay 0/1, continuous proxies keep their raw values
df[binary_proxies] = df[binary_proxies].astype(int)
df[continuous_proxies] = df[continuous_proxies].astype(float)   # some arrive as bool/int

# ---------------------------------------------------------------- MERGE NEAR-DUPLICATE BINARY PROXIES

# Some lists flag (almost) exactly the same authors -- e.g. reading lists copied from a common
# template. Kept apart they act as one item counted several times: in the FA they make the
# correlation matrix near-singular (Heywood cases, a factor that is just "these lists").
# Tested at author level (one row per author), since these are author-level proxies:
#   1. redundancy: phi (= Pearson r on 0/1) above REDUNDANT_R between every pair, and the share
#      of authors on which all lists in the group agree
#   2. Cochran's Q (McNemar for k items): H0 = the lists flag the same SHARE of authors. A
#      significant Q means one list is broader (e.g. a superset), not that they disagree on who
#      is canonical; non-significance alone does not prove they are the same list.
# Merge rule: every pair above REDUNDANT_R. Merged column = 1 if the author is on ANY of the lists.
REDUNDANT_R = 0.95


def cochrans_q(B):
    """Cochran's Q test for k related binary items (rows = cases). Returns (Q, p)."""
    B = np.asarray(B, dtype=int)
    k = B.shape[1]
    col_tot, row_tot, n_pos = B.sum(axis=0), B.sum(axis=1), B.sum()
    denom = k * n_pos - (row_tot ** 2).sum()
    if denom == 0:                       # all lists identical on every case
        return 0.0, 1.0
    q = (k - 1) * (k * (col_tot ** 2).sum() - n_pos ** 2) / denom
    return q, chi2_dist.sf(q, k - 1)


def redundant_groups(B, threshold):
    """Groups of columns linked by |r| > threshold (connected components)."""
    r = B.corr()
    adj = (r.abs() > threshold) & ~np.eye(len(r), dtype=bool)
    groups, seen = [], set()
    for c in r.columns:
        if c in seen or not adj[c].any():
            continue
        comp, stack = set(), [c]
        while stack:
            x = stack.pop()
            if x not in comp:
                comp.add(x)
                stack += list(r.index[adj[x]])
        seen |= comp
        groups.append([col for col in r.columns if col in comp])   # keep original order
    return groups, r


auth_level = df.groupby(AUTHOR_COL)[binary_proxies].max()
merge_groups, r_auth = redundant_groups(auth_level, REDUNDANT_R)

merge_rows = []
for group in merge_groups:
    B = auth_level[group]
    pair_r = [r_auth.at[a, b] for i, a in enumerate(group) for b in group[i + 1:]]
    agree = (B.nunique(axis=1) == 1).mean()
    q, p = cochrans_q(B)
    # merged name: shared prefix/suffix kept, list names joined with "+"
    prefix = "auth_mention_" if all(c.startswith("auth_mention_") for c in group) else ""
    suffix = "_" + group[0].rsplit("_", 1)[1] if len({c.rsplit("_", 1)[1] for c in group}) == 1 else ""
    parts = [c[len(prefix):len(c) - len(suffix)] for c in group]
    merged = prefix + "+".join(parts) + suffix
    merge_rows.append({
        "merged_proxy": merged,
        "lists": "; ".join(parts),
        "n_authors_flagged": " / ".join(str(int(B[c].sum())) for c in group),
        "min_phi": min(pair_r),
        "max_phi": max(pair_r),
        "pct_authors_all_agree": agree * 100,
        "cochran_Q": q,
        "p": p,
    })
    # merge on the title-level frame; the merged column replaces the first list in place
    df[merged] = df[group].max(axis=1)
    proxy_cols = [merged if c == group[0] else c for c in proxy_cols if c not in group[1:]]
    binary_proxies = [merged if c == group[0] else c for c in binary_proxies if c not in group[1:]]

if merge_rows:
    merge_table = pd.DataFrame(merge_rows)
    print(f"Merged near-duplicate proxies (author level, n = {len(auth_level)} authors, "
          f"phi > {REDUNDANT_R}):")
    print(merge_table.round(3).to_string(index=False))
    save_latex_table(merge_table.round(3), LATEX_PATH,
                     caption=f"Near-duplicate binary proxies merged before the factor analysis "
                             f"(author level, every pairwise $\\phi > {REDUNDANT_R}$). "
                             f"Cochran's Q tests whether the lists flag the same share of authors.",
                     label="tab:merged_proxies")
else:
    print(f"No binary proxy pairs with phi > {REDUNDANT_R}; nothing merged.")

PROXY_SETS = {"fa": proxy_cols}

# %%
# ---------------------------------------------------------------- OPTIONAL: DEDUPLICATE PROXY VECTORS

# Two titles by the same author often have identical proxy vectors (author-level proxies are
# constant per author). Some methods treat such duplicates as mutually reinforcing, inflating
# prolific authors. With USE_DEDUPLICATED_VECTORS = True (CONFIG), exact within-author duplicates
# are collapsed to one row; titles differing on ANY proxy stay distinct.


def get_deduplicated_df(df, cols, author_col=AUTHOR_COL):
    """Within each author's titles, drop rows that are exact duplicates on cols.
    Titles by different authors are never merged, even if their vectors match."""
    df = df.reset_index(drop=True)
    out = (df.groupby(author_col, group_keys=False)
             .apply(lambda g: g.drop_duplicates(subset=cols, keep="first"))
             .sort_index()
             .reset_index(drop=True))
    print(f"[dedup, within-author only] {len(df)} rows -> {len(out)} unique rows "
          f"({len(df) - len(out)} collapsed)")
    return out


df_analysis = get_deduplicated_df(df, PROXY_SETS["fa"]) if USE_DEDUPLICATED_VECTORS else df
df_analysis.head()


# %%
# ---------------------------------------------------------------- VIS 1: CONTINUOUS PROXY HISTOGRAMS

# for col in continuous_proxies:
#     plt.figure(figsize=(5, 4))
#     plt.hist(df_analysis[col], bins=30, color="skyblue", edgecolor="black")
#     plt.title(f"Histogram of {col}")
#     plt.xlabel(col)
#     plt.ylabel("Frequency")
#     plt.grid(axis="y", alpha=0.75)
#     plt.tight_layout()
#     plt.show()

# %%
# ---------------------------------------------------------------- VIS 2: PROXY HEATMAP

# columns grouped by proxy type, one block each (red lines between blocks).
# Rows = authors after dedup (one row per deduplicated proxy vector), titles without; sorted so
# the most-filled rows are on top: by number of proxies > 0, ties broken by the continuous values.
# DISPLAY only: binary white = 1, black = 0; continuous proxies are rank-transformed (0 stays 0,
# positive values become their percentile among the positive values), so they run
# white -> grey -> black instead of a few huge values washing everything out.
HEAT_GROUP_RULES = [   # (label, test) -- first match wins; unmatched columns go to "Other"
    ("Wikipedia", lambda c: "wikipedia" in c),
    ("Reading lists", lambda c: c.endswith("_readinglist")),
    ("Literary histories", lambda c: "registry" in c),
    ("Reclam", lambda c: "reclam" in c),
]

heat_cols_all = [c for c in proxy_cols if c in continuous_proxies or c in binary_proxies]

heat_groups = {}
for c in heat_cols_all:
    label = next((lab for lab, test in HEAT_GROUP_RULES if test(c)), "Other")
    heat_groups.setdefault(label, []).append(c)
for label in heat_groups:   # continuous columns first within each block
    heat_groups[label].sort(key=lambda c: c not in continuous_proxies)
heat_cols = [c for g in heat_groups.values() for c in g]

vals = df_analysis[heat_cols].astype(float)
for c in heat_cols:
    if c in continuous_proxies:
        v = vals[c]
        vals[c] = v.where(v > 0).rank(pct=True).fillna(0)
order = (pd.DataFrame({"n": (vals > 0).sum(axis=1), "cont": vals[continuous_proxies].sum(axis=1)})
         .sort_values(["n", "cont"], ascending=False).index)
display_vals = vals.loc[order].reset_index(drop=True)
row_authors = df_analysis.loc[order, AUTHOR_LABEL_COL].reset_index(drop=True)
fill_rate = (df_analysis[heat_cols] > 0).mean()
n_rows = len(display_vals)


# short tick labels: the block label already says what kind of proxy it is
def short_label(c):
    return re.sub(r"^(auth_mention_|auth_|title_mention_)|(_readinglist|_nameregistry)$", "", c)


plt.figure(figsize=(15, 9))
sns.heatmap(display_vals, cmap="Greys_r", vmin=0, vmax=1, cbar=False)
for spine in plt.gca().spines.values():   # frame, so the white (filled) part stands out from the page
    spine.set_visible(True)
plt.xticks(np.arange(len(heat_cols)) + 0.5,
           [f"{short_label(c)} ({fill_rate[c]:.0%})" for c in heat_cols], rotation=90, fontsize=7)

# red lines between proxy blocks; block labels on top
bounds = np.concatenate([[0], np.cumsum([len(g) for g in heat_groups.values()])])
for x in bounds[1:-1]:
    plt.axvline(x, color="tab:red", linewidth=1.5)
for label, lo, hi in zip(heat_groups, bounds[:-1], bounds[1:]):
    plt.text((lo + hi) / 2, -n_rows * 0.01, label, ha="center", va="bottom", fontsize=9)

# y axis: author label every LABEL_EVERY rows (right-hand side), share of rows on the left
LABEL_EVERY = max(1, n_rows // 45)   # ~45 labels, whatever the number of rows
for i in range(0, n_rows, LABEL_EVERY):
    a = row_authors.iat[i]
    plt.text(len(heat_cols) + 0.5, i + 0.5, str(a).split(" ")[-1].title() if pd.notna(a) else "",
             va="center", fontsize=8)
plt.yticks([n_rows * x / 10 for x in range(11)], [f"{x * 10}%" for x in range(11)])
plt.xlabel("Canon proxy (share of rows with a value > 0)")
plt.ylabel(f"{ROW_UNIT.capitalize()} (n = {n_rows}), sorted by number of proxies > 0")
savefig("proxy_heatmap")

# %%
# ---------------------------------------------------------------- PROXY DIAGNOSTICS

def proxy_diagnostics(df, cols, auth_col=AUTHOR_COL, weak_itc_threshold=0.3, low_coverage_threshold=5.0):
    """Cronbach's alpha, item-total correlations (Spearman, item vs. sum of the others)
    and coverage per proxy. Returns (table, alpha).
    NOTE: on unscaled data the total (and so alpha and the item-total correlations) is
    dominated by the large-valued continuous proxies (Wikipedia word counts)."""
    X_df = df[cols]
    n_total, n_items = X_df.shape

    item_vars = X_df.var(axis=0, ddof=1)
    total = X_df.sum(axis=1)
    alpha = (n_items / (n_items - 1)) * (1 - item_vars.sum() / total.var(ddof=1))

    n_auth_total = df[auth_col].nunique()
    rows = []
    for col in cols:
        flagged = df[col] > 0
        rows.append({
            "proxy": col,
            "item_total_corr": X_df[col].corr(total - X_df[col], method="spearman"),
            "pct_flagged_rows": flagged.mean() * 100,
            "pct_unique_authors_flagged": df.loc[flagged, auth_col].nunique() / n_auth_total * 100,
        })
    result = pd.DataFrame(rows).sort_values("item_total_corr").reset_index(drop=True)
    result["weak_itc"] = result["item_total_corr"] < weak_itc_threshold
    result["low_coverage"] = result["pct_flagged_rows"] < low_coverage_threshold
    result["weak_itc_and_low_coverage"] = result["weak_itc"] & result["low_coverage"]

    print(f"Cronbach's alpha: {alpha:.3f}  (n_items={n_items}, n_obs={n_total})")
    return result, alpha

for set_name in PROXY_SETS:
    print(f"\n--- proxy set: {set_name} ---")
    diagnostics_df, alpha = proxy_diagnostics(df_analysis, PROXY_SETS[set_name], auth_col=AUTHOR_COL)
    print(diagnostics_df.round(3).to_string(index=False))

# %%
# ---------------------------------------------------------------- SIMPLE AGGREGATE SCORE

# number of binary proxies a title is flagged on; no scaling, so the continuous proxies are
# left out of this simple score
df_analysis["simple_binary_sum"] = df_analysis[binary_proxies].sum(axis=1)

display(df_analysis[[AUTHOR_LABEL_COL, "simple_binary_sum"]]
        .sort_values("simple_binary_sum", ascending=False).head(20))

# %%
# ---------------------------------------------------------------- FACTOR ANALYSIS

# Why FA, not IRT? (both latent-variable models)
# - FA treats all inputs as continuous and works on the correlation matrix, so unscaled
#   continuous proxies and 0/1 binary proxies sit on the same footing without a special
#   binary link function (and without scaling the data first)
# - loadings play the role of IRT discriminations: how strongly each proxy tracks the construct
# - standard diagnostics (KMO, Bartlett) that reviewers recognise

FA_PROXIES = PROXY_SETS["fa"]
X = df_analysis[FA_PROXIES].to_numpy(dtype=np.float64)

Xdf = pd.DataFrame(X, columns=FA_PROXIES)

# 1) Spalten ohne Varianz bzw. mit NaN
print("std == 0 :", Xdf.columns[Xdf.std() == 0].tolist())
print("NaN      :", Xdf.columns[Xdf.isna().any()].tolist())

# 2) identische Spalten
dup = Xdf.T.duplicated(keep=False)
print("Duplikate:", Xdf.columns[dup].tolist())

# 3) Rang der Matrix: Rang < Anzahl Spalten heißt lineare Abhängigkeit
print("Rang:", np.linalg.matrix_rank(Xdf.to_numpy()), "von", Xdf.shape[1], "Spalten")

# 4) stark korrelierte Paare
corr = Xdf.corr()
pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
print(pairs[pairs.abs() > 0.95].sort_values())

# factor-count sweep: which k give a proper (no Heywood cases), well-identified solution?
# method="ml" to match the main fit below; k = 1 included as the "one general canon" baseline
sweep_df, sweep_loadings, sweep_uniquenesses, sweep_variances, best_k = run_factor_sweep(
    X, FA_PROXIES, factor_range=range(1, 9), method="ml")
display(sweep_df)
print(f"largest well-identified k: {best_k} (an upper bound, not the choice)")

# LaTeX table for the paper
sweep_tex = pd.DataFrame({
    "$k$": sweep_df["n_factors"],
    "Cum. var.": sweep_df["cumulative_var"].round(3),
    "$\\Delta$ var.": sweep_df["incremental_var"].round(3),
    "SS loadings (last factor)": sweep_df["last_factor_var"].round(2),
    "Heywood cases": sweep_df["n_heywood_cases"],
    "Min. uniqueness": sweep_df["min_uniqueness"].round(3),
    "Weak factors": sweep_df["n_weak_factors"],
    "Proper": sweep_df["proper_solution"].map({True: "yes", False: "no"}),
})
tex = sweep_tex.to_latex(index=False, escape=False, na_rep="--", float_format="%.3f",
                         caption=f"Factor-count sweep (ML, promax; {X.shape[1]} proxies, "
                                 f"$n = {X.shape[0]}$). Cum. var.: cumulative share of variance "
                                 f"explained; $\\Delta$ var.: change from $k-1$; Heywood cases: "
                                 f"uniquenesses $\\leq 0$; weak factors: fewer than three loadings "
                                 f"$|\\lambda| > 0.4$.",
                         label="tab:factor_sweep")
with open(LATEX_PATH, "a") as f:
    f.write(tex + "\n\n")
print(f"appended table 'tab:factor_sweep' to {LATEX_PATH}")

# %%

# CONFIG!


N_FACTORS = 2   # based on the factor sweep and parallel analysis
F_NAMES = [f"F{i + 1}" for i in range(N_FACTORS)]

kmo_all, kmo_model = calculate_kmo(X)
chi2, p_value = calculate_bartlett_sphericity(X)
print(f"KMO: {kmo_model:.3f} (>0.6 acceptable) | Bartlett chi2={chi2:.1f}, p={p_value:.4e}")

fa = FactorAnalyzer(n_factors=N_FACTORS, method="ml", rotation="promax")
fa.fit(X)

loadings = pd.DataFrame(fa.loadings_, index=FA_PROXIES, columns=F_NAMES)
uniquenesses = pd.Series(fa.get_uniquenesses(), index=FA_PROXIES, name="uniqueness")
variance, _, cumulative = fa.get_factor_variance()

print("Factor loadings:")
print(loadings.round(3))
print("\nVariance explained per factor:", dict(zip(F_NAMES, np.round(variance, 3))))
print("Cumulative variance explained:", dict(zip(F_NAMES, np.round(cumulative, 3))))
print("\nUniquenesses:")
print(uniquenesses.round(3))
print()

print(uniquenesses.sort_values().head())

# %%
# parallel analysis: real eigenvalues vs. those of random normal data of the same shape

def parallel_analysis(X, fa_fitted, n_iter=10):
    n_obs, n_vars = X.shape
    real_ev, _ = fa_fitted.get_eigenvalues()
    random_evs = np.zeros((n_iter, n_vars))
    for i in range(n_iter):
        fa_random = FactorAnalyzer(n_factors=n_vars, rotation=None)
        fa_random.fit(rng.normal(size=(n_obs, n_vars)))
        random_evs[i], _ = fa_random.get_eigenvalues()
    return real_ev, random_evs.mean(axis=0)


real_ev, random_ev = parallel_analysis(X, fa)

plt.figure(figsize=(6, 3))
plt.plot(range(1, len(real_ev) + 1), real_ev, marker="x", label="Actual data", color="teal")
plt.plot(range(1, len(random_ev) + 1), random_ev, marker="x", linestyle="--", label="Random data (mean)", color="grey")
plt.axhline(1, color="black", linestyle="--", alpha=0.7, linewidth=1)
plt.xticks(range(1, len(real_ev) + 1))
plt.xlabel("Factor number")
plt.ylabel("Eigenvalue")
plt.title("Parallel analysis")
plt.legend()
savefig("parallel_analysis")

# %%
# bootstrapped loadings: SD of each loading over resamples (factors aligned to the reference fit)

def bootstrap_loadings(X, n_factors, n_boot=100, 
                       rotation="promax", method="ml"):
    ref = FactorAnalyzer(n_factors=n_factors, rotation=rotation, method=method).fit(X).loadings_
    boots, skipped = [], 0
    for _ in range(n_boot):
        idx = rng.choice(len(X), size=len(X), replace=True)
        Xb = X[idx]
        if (Xb.std(axis=0) == 0).any():          # a proxy is constant in this resample
            skipped += 1
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")    # "failed to converge" -> exception -> skipped
                warnings.filterwarnings("ignore", message=".*force_all_finite.*", category=FutureWarning)
                L = FactorAnalyzer(n_factors=n_factors, rotation=rotation, method=method).fit(Xb).loadings_
        except Exception:
            skipped += 1
            continue
        if not np.isfinite(L).all():
            skipped += 1
            continue
        # align factor order and sign to the reference by max |correlation|
        aligned = []
        for ref_col in range(n_factors):
            corrs = [np.corrcoef(ref[:, ref_col], L[:, c])[0, 1] for c in range(n_factors)]
            best = int(np.argmax(np.abs(corrs)))
            aligned.append(L[:, best] * np.sign(corrs[best]))
        boots.append(np.column_stack(aligned))
    print(f"Bootstrap: {len(boots)} valid resamples, {skipped} skipped of {n_boot}")
    return np.array(boots)


# SET THE N SAMPLES HERE; 50 fine for testing; 100-200 for more robust estimates

boot = bootstrap_loadings(X, N_FACTORS, n_boot=100)#100)
loading_sd = pd.DataFrame(boot.std(axis=0), index=FA_PROXIES, columns=F_NAMES)

# rows grouped by dominant factor
dominant = loadings.abs().idxmax(axis=1)
row_order = dominant.sort_values().index
L_sorted, SD_sorted = loadings.loc[row_order], loading_sd.loc[row_order]

BLANKOUT = 0.1   # loadings below this |value| are not annotated
DARK = 0.5       # above this |value| the cell is dark enough for white text

# %%

def key_to_citation(key: str, and_word: str = "and", et_al: str = "et al.") -> str:
    """
    Convert BibTeX-style keys like 'schmitz-emans2009', 'willems_miller2012a'
    or 'beutin_et_al2001' into 'Schmitz-Emans (2009)',
    'Willems and Miller (2012a)' and 'Beutin et al. (2001)'.
    """
    key = key.strip()

    # Split off the year (with optional letter suffix) at the end
    m = re.fullmatch(r"(.+?)(\d{4}[a-z]?)", key)
    if not m:
        raise ValueError(f"Unexpected format: {key!r}")
    names_part, year = m.groups()

    # Authors are separated by underscores (hyphens belong to double-barrelled names)
    parts = [p for p in names_part.split("_") if p]

    # Detect "et al" (split into "et", "al")
    has_et_al = len(parts) >= 2 and parts[-2:] == ["et", "al"]
    if has_et_al:
        parts = parts[:-2]

    def format_name(name: str) -> str:
        # Capitalise each part of a double-barrelled name: schmitz-emans -> Schmitz-Emans
        return "-".join(p.capitalize() for p in name.split("-"))

    authors = [format_name(p) for p in parts]

    if has_et_al:
        author_str = f"{authors[0]} {et_al}"
    elif len(authors) == 1:
        author_str = authors[0]
    elif len(authors) == 2:
        author_str = f"{authors[0]} {and_word} {authors[1]}"
    else:
        author_str = ", ".join(authors[:-1]) + f", {and_word} {authors[-1]}"

    return f"{author_str} {year}"


def clean_proxy_labels(row_order):
    """Readable y-labels for the loadings heatmap."""
    labels = []
    for label in row_order:
        label = label.replace("auth_", "").replace("mention_", "")
        if "readinglist" in label:
            label = "Reading List: " + label.replace("_readinglist", "")
            label = label.replace("o.J.", "ND")
        elif "nameregistry" in label:
            label = "Literary History: " + key_to_citation(label.replace("_nameregistry", ""))
        elif "wikipedia" in label:
            label = "Wikipedia: " + label.replace("_de", "").replace("wikipedia_", "").replace("_", " ").title()
        elif "reclam" in label:
            label = "Reclam: " + label.replace("reclam_", "").title()
        labels.append(label)
    return labels


# apply cleaning
clean_labels = clean_proxy_labels(row_order)   

# function to bold the prefix
def bold_prefix(label):
    """'Reading List: Bochum' -> bold 'Reading List:' + normal ' Bochum'."""
    if ": " not in label:
        return label
    prefix, rest = label.split(": ", 1)
    return r"$\bf{" + prefix.replace(" ", r"\ ") + r":}$ " + rest

# apply bolding to the clean labels
clean_labels = [bold_prefix(l) for l in clean_labels]


plt.figure(figsize=(8, 17), dpi=150)
ax = plt.gca()
sns.heatmap(L_sorted, cmap="RdGy_r", center=0, annot=False, cbar=False, ax=ax)
for r, proxy in enumerate(row_order):
    for c, f in enumerate(F_NAMES):
        val, sd = L_sorted.at[proxy, f], SD_sorted.at[proxy, f]
        if abs(val) < BLANKOUT:
            continue
        dark = abs(val) > DARK
        ax.text(c + 0.5, r + 0.35, f"{val:.2f}", ha="center", va="center", fontsize=10,
                color="white" if dark else "black")
        ax.text(c + 0.5, r + 0.7, f"±{sd:.2f}", ha="center", va="center", fontsize=8,
                color="lightgray" if dark else "dimgray")

plt.yticks(np.arange(len(row_order)) + 0.5, clean_labels, rotation=0)
plt.xticks(np.arange(N_FACTORS) + 0.5, F_NAMES, rotation=0)
savefig("fa_loadings_heatmap")

salient = L_sorted.abs().to_numpy() >= BLANKOUT
print(f"Average bootstrap SD, all loadings: {SD_sorted.to_numpy().mean():.3f}")
print(f"Average bootstrap SD, salient loadings (|loading| >= {BLANKOUT}): {SD_sorted.to_numpy()[salient].mean():.3f}")

# %%
# factor correlation. With 2 first-order factors a second-order (general) factor is NOT
# identified -- one correlation, two loadings -- so we report the promax factor correlation
# instead: how strongly the two facets of the canon go together.
phi = pd.DataFrame(fa.phi_, index=F_NAMES, columns=F_NAMES)
print("Factor correlation matrix (promax):")
print(phi.round(3))

# %%
# ---------------------------------------------------------------- AGGREGATES

# 1) one share per FA-confirmed group (share of the lists / literary histories an author is in)
READINGLISTS = [c for c in FA_PROXIES if c.endswith("_readinglist")]
REGISTRIES = [c for c in FA_PROXIES if c.endswith("_nameregistry")]
UNDECIDED = [c for c in FA_PROXIES if c not in READINGLISTS + REGISTRIES]   # Wikipedia, Reclam

# check that the groups really are the two factors (all items of a group on one factor)
for name, cols in [("reading lists", READINGLISTS), ("literary histories", REGISTRIES)]:
    print(f"{name}: dominant factor counts {dominant[cols].value_counts().to_dict()}")

df_analysis["readinglist_share"] = df_analysis[READINGLISTS].mean(axis=1)
df_analysis["registry_share"] = df_analysis[REGISTRIES].mean(axis=1)

# 2) Spearman heatmap: aggregates + the undecided proxies. Rule (by eye): an undecided proxy
#    (group) stays separate if it correlates clearly more with itself than with the closer
#    aggregate; otherwise it is merged into that aggregate.
AGG_COLS = ["readinglist_share", "registry_share"] + UNDECIDED
label_map = {
    "readinglist_share": f"Reading lists\n(share of {len(READINGLISTS)})",
    "registry_share": f"Literary histories\n(share of {len(REGISTRIES)})",
    "wikipedia_word_count_wikipedia_de": "Wikipedia:\nword count",
    "wikipedia_cross_mentions_de": "Wikipedia:\ncross mentions",
    "auth_reclam_current": "Reclam:\ncurrent",
    "auth_reclam_marquardt": "Reclam:\nMarquardt",
}

# lets see the correlation...
agg_corr = df_analysis[AGG_COLS].corr(method="spearman")
rows = []
for a, b in combinations(AGG_COLS, 2):
    rho, p = spearmanr(df_analysis[a], df_analysis[b])
    rows.append({"var1": a, "var2": b, "rho": rho, "p": p, "n": len(df_analysis)})
corr_long = pd.DataFrame(rows).sort_values("rho", key=abs, ascending=False)
print(corr_long.round(4).to_string(index=False))

plt.figure(figsize=(8, 6))
sns.heatmap(agg_corr.rename(index=label_map, columns=label_map),
            mask=np.triu(np.ones_like(agg_corr, dtype=bool)), annot=True, fmt=".2f",
            cmap="coolwarm", vmin=-1, vmax=1, square=True, cbar=False)
savefig("aggregate_spearman_heatmap")

# %%


# HOW TO AGGREGATE STUFF?

# 3) final group scores + binary targets -- SET BY HAND from the heatmap above

# SETTINGS
min_lithis = 3              # binary scholarly: in >= 3 literary histories
min_reading_lists = 3       # binary teaching: on >= 3 reading lists (Reclam current counts as one)
# binary scholarly, Wikipedia part: at least the mean number of cross mentions (skewed, so the
# mean is well above the median -- a deliberately strict bar)
min_cross_mentions = df_analysis["wikipedia_cross_mentions_de"].mean()

SCHOLARLY_RULE = "or"       # "or": histories OR Wikipedia | "and": both required
# Wikipedia word count: almost every author has a page (word count > 0 for ~97%), so it says
# little about canonicity on its own and correlates 0.66 with the cross mentions anyway.
# False = leave it out entirely (default); True = use it in the score AND require
# word count >= its mean in the Wikipedia part of the binary
USE_WIKI_WORDCOUNT = False

# Proxies
TEACHING_EXTRA = ["auth_reclam_current"]           # 0/1 list, counted as one more reading list
WIKI_PROXIES = ["wikipedia_cross_mentions_de"] + (["wikipedia_word_count_wikipedia_de"] if USE_WIKI_WORDCOUNT else [])
SEPARATE = ["auth_reclam_marquardt"]               # kept on its own (or dropped)

# 1) teaching/editions: share of the reading lists + Reclam current (all 0/1, so they combine directly)
df_analysis["teaching_score"] = df_analysis[READINGLISTS + TEACHING_EXTRA].mean(axis=1)

# 2) scholarly/public: literary-history share and Wikipedia are on different scales (share vs.
#    counts), so each becomes a percentile rank (0-1, only the order counts). Wikipedia is
#    averaged first, so histories and Wikipedia weigh 50/50 however many Wikipedia proxies are used.
#    Note: ties get the average rank, so authors with 0 do not get rank 0 (e.g. "in no history"
#    ~ the middle of the tied block); the order within each proxy is still right.
r = lambda c: df_analysis[c].rank(pct=True)
wiki_rank = pd.concat([r(c) for c in WIKI_PROXIES], axis=1).mean(axis=1)
df_analysis["scholarly_score"] = (r("registry_share") + wiki_rank) / 2

# 3) binary targets for the classification

# for the BINARY targets we want to impose thresholds, ie min 3 registries/reading list scores, min mean crossmentions etc
n_lithis = df_analysis[REGISTRIES].sum(axis=1)
n_reading_lists = df_analysis[READINGLISTS + TEACHING_EXTRA].sum(axis=1)
hist_ok = n_lithis >= min_lithis
wiki_ok = df_analysis["wikipedia_cross_mentions_de"] >= min_cross_mentions

if USE_WIKI_WORDCOUNT:
    wiki_ok &= df_analysis["wikipedia_word_count_wikipedia_de"] >= df_analysis["wikipedia_word_count_wikipedia_de"].mean()


df_analysis["scholarly_canon_binary"] = ((hist_ok | wiki_ok) if SCHOLARLY_RULE == "or"
                                         else (hist_ok & wiki_ok)).astype(int)
df_analysis["teaching_canon_binary"] = (n_reading_lists >= min_reading_lists).astype(int)

# and an "all" canon binary, positive if both scholarly and teaching criteria are met
df_analysis["all_canon_binary"] = (df_analysis["scholarly_canon_binary"]
                                   & df_analysis["teaching_canon_binary"]).astype(int)   # positive in both

BINARY_TARGETS = ["scholarly_canon_binary", "teaching_canon_binary", "all_canon_binary"]
print(f"min cross mentions (mean): {min_cross_mentions:.1f} | Wikipedia proxies: {WIKI_PROXIES}")
print(f"histories >= {min_lithis}: {hist_ok.mean():.3f} | Wikipedia criterion: {wiki_ok.mean():.3f} "
      f"| rule: {SCHOLARLY_RULE}")
for col in BINARY_TARGETS:
    print(f"{col}: {df_analysis[col].mean():.3f} ({df_analysis[col].sum()} of {len(df_analysis)})")

# how related are the two groups?
rho_groups = spearmanr(df_analysis["teaching_score"], df_analysis["scholarly_score"])[0]
print(f"Spearman teaching vs scholarly score: {rho_groups:.3f}")
print("binary overlap (rows: scholarly, cols: teaching):")
print(pd.crosstab(df_analysis["scholarly_canon_binary"], df_analysis["teaching_canon_binary"]))
for score in ("teaching_score", "scholarly_score"):
    print(f"\nTop 15 by {score}:")
    display(df_analysis[[AUTHOR_LABEL_COL, score]].sort_values(score, ascending=False).head(15).round(3))

# one row per author for the classification step
scores_path = RESULTS / f"{ts}_author_canon_scores_{USED_WHAT}.csv"
(df_analysis[[AUTHOR_COL, AUTHOR_LABEL_COL, "readinglist_share", "registry_share",
              "teaching_score", "scholarly_score"] + BINARY_TARGETS + UNDECIDED]
 .drop_duplicates(AUTHOR_COL)
 .to_csv(scores_path, index=False))
print(f"saved {scores_path}")

# %%
