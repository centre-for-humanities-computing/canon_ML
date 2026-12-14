# %%
"""
Factor analysis of the canon proxies, same procedure for both corpora:

    CORPUS=de python src/proxy_fa.py
    CORPUS=dk python src/proxy_fa.py

  1. author-level proxy table (one row per author); near-duplicate binary lists merged
     (phi > 0.95, tested with Cochran's Q), plus the corpus' own FA_MERGES (config)
  2. proxy heatmap (coverage per proxy, authors sorted by number of proxies)
  3. KMO / Bartlett, factor-count sweep (ML, promax), parallel analysis
  4. ML + promax fit with N_FACTORS (config), bootstrapped loadings heatmap, factor correlations

Outputs: figs/<corpus>/fa_*.pdf, results/<corpus>/fa_tables.tex, results/<corpus>/fa_loadings.csv
"""
import warnings
warnings.filterwarnings("ignore", message=".*force_all_finite.*", category=FutureWarning)

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from factor_analyzer import FactorAnalyzer, calculate_bartlett_sphericity, calculate_kmo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import ROOT, author_level, label, load_config, load_corpus, merge_near_duplicates, proxy_types  # noqa: E402
from factor_utils.factor_sweep import run_factor_sweep  # noqa: E402

cfg = load_config()
FIGS = ROOT / "figs" / cfg.CORPUS
RESULTS = ROOT / "results" / cfg.CORPUS
for folder in (FIGS, RESULTS):
    folder.mkdir(parents=True, exist_ok=True)
TEX = RESULTS / "fa_tables.tex"
TEX.write_text("")

RANDOM_SEED = 17
N_BOOT = 100          # bootstrap resamples for the loading SDs
BLANKOUT = 0.1        # loadings below this |value| are not annotated
rng = np.random.default_rng(RANDOM_SEED)


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIGS / f"fa_{name}.pdf", dpi=300, bbox_inches="tight")
    plt.show()


def add_tex(table, caption, tab_label, **kw):
    with open(TEX, "a") as f:
        f.write(table.to_latex(index=False, caption=caption, label=tab_label, **kw) + "\n\n")


# %%
# ---------------------------------------------------------------- 1. AUTHOR-LEVEL PROXIES

df = load_corpus(cfg)
df, cols, merges = merge_near_duplicates(df, cfg, cfg.PROXY_COLS)
for name, (group, how) in cfg.FA_MERGES.items():
    df[name] = df[group].sum(axis=1) if how == "sum" else df[group].max(axis=1)
    cols = [c for c in cols if c not in group] + [name]

A = author_level(df, cfg, cols)
A = A.loc[:, A.std() > 0]             # a proxy without variance cannot enter the FA
cols = list(A.columns)
binary, continuous = proxy_types(A, cols)
names = df.groupby(cfg.AUTHOR_COL)[cfg.AUTHOR_LABEL_COL].first().reindex(A.index)
print(f"{cfg.CORPUS}: {len(df)} texts, {len(A)} authors, {len(cols)} proxies "
      f"({len(binary)} binary, {len(continuous)} continuous)")

if len(merges):
    print(merges.round(3).to_string(index=False))
    add_tex(merges.round(3),
            f"Near-duplicate binary proxies merged before the factor analysis (author level, every "
            f"pairwise $\\phi > 0.95$). Cochran's $Q$ tests whether the lists flag the same share of authors.",
            "tab:merged_proxies_" + cfg.CORPUS)

# %%
# ---------------------------------------------------------------- 2. PROXY HEATMAP

blocks = {}
for c in cols:
    lab = next((l for l, keys in cfg.HEAT_GROUPS if any(k in c for k in keys)), "Other")
    blocks.setdefault(lab, []).append(c)
heat_cols = [c for b in blocks.values() for c in sorted(b, key=lambda c: c in binary)]

vals = A[heat_cols].copy()
for c in continuous:                  # display only: positive values -> percentile rank
    vals[c] = vals[c].where(vals[c] > 0).rank(pct=True).fillna(0)
order = (vals > 0).sum(axis=1).sort_values(ascending=False, kind="stable").index
vals = vals.loc[order]
fill = (A[heat_cols] > 0).mean()

plt.figure(figsize=(max(8, 0.22 * len(heat_cols)), 9))
sns.heatmap(vals.reset_index(drop=True), cmap="Greys_r", vmin=0, vmax=1, cbar=False)
for s in plt.gca().spines.values():
    s.set_visible(True)
plt.xticks(np.arange(len(heat_cols)) + 0.5,
           [f"{label(cfg, c).split(': ', 1)[-1]} ({fill[c]:.0%})" for c in heat_cols], rotation=90, fontsize=7)
bounds = np.cumsum([0] + [len(b) for b in blocks.values()])
for x in bounds[1:-1]:
    plt.axvline(x, color="tab:red", lw=1.5)
for lab, lo, hi in zip(blocks, bounds[:-1], bounds[1:]):
    plt.text((lo + hi) / 2, -len(vals) * 0.01, lab, ha="center", va="bottom", fontsize=9)
step = max(1, len(vals) // 45)
for i in range(0, len(vals), step):
    plt.text(len(heat_cols) + 0.5, i + 0.5, str(names.loc[vals.index[i]]).title(), va="center", fontsize=7)
plt.yticks([len(vals) * x / 10 for x in range(11)], [f"{x * 10}%" for x in range(11)])
plt.ylabel(f"Authors (n = {len(vals)}), sorted by number of proxies > 0")
savefig("proxy_heatmap")

# %%
# ---------------------------------------------------------------- 3. SUITABILITY, FACTOR SWEEP, PARALLEL ANALYSIS

X = A[cols].to_numpy(dtype=float)
_, kmo = calculate_kmo(X)
chi2, p_bart = calculate_bartlett_sphericity(X)
print(f"KMO = {kmo:.3f} | Bartlett chi2 = {chi2:.1f}, p = {p_bart:.2e}")

sweep, _, _, _, best_k = run_factor_sweep(X, cols, factor_range=range(1, 9), method="ml")
print(sweep.round(3).to_string(index=False))
print(f"largest well-identified k: {best_k} (upper bound, not the choice); N_FACTORS in config: {cfg.N_FACTORS}")
add_tex(pd.DataFrame({
    "$k$": sweep["n_factors"], "Cum. var.": sweep["cumulative_var"].round(3),
    "$\\Delta$ var.": sweep["incremental_var"].round(3), "Heywood cases": sweep["n_heywood_cases"],
    "Min. uniqueness": sweep["min_uniqueness"].round(3), "Weak factors": sweep["n_weak_factors"],
    "Proper": sweep["proper_solution"].map({True: "yes", False: "no"})}),
    f"Factor-count sweep ({cfg.CORPUS.upper()}; ML, promax; {len(cols)} proxies, $n = {len(A)}$ authors). "
    f"KMO = {kmo:.2f}. Heywood cases: uniquenesses $\\leq 0$; weak factors: fewer than three loadings "
    f"$|\\lambda| > 0.4$.", "tab:factor_sweep_" + cfg.CORPUS, escape=False, na_rep="--")

fa_all = FactorAnalyzer(n_factors=len(cols), rotation=None).fit(X)
real_ev, _ = fa_all.get_eigenvalues()
rand_ev = np.mean([FactorAnalyzer(n_factors=len(cols), rotation=None)
                   .fit(rng.normal(size=X.shape)).get_eigenvalues()[0] for _ in range(20)], axis=0)
n_parallel = int(np.argmax(real_ev <= rand_ev)) if (real_ev <= rand_ev).any() else len(real_ev)
print(f"parallel analysis: {n_parallel} factors above random eigenvalues")
plt.figure(figsize=(6, 3))
k_show = min(15, len(real_ev))
plt.plot(range(1, k_show + 1), real_ev[:k_show], marker="x", color="teal", label="Actual data")
plt.plot(range(1, k_show + 1), rand_ev[:k_show], marker="x", ls="--", color="grey", label="Random data (mean)")
plt.xlabel("Factor number"); plt.ylabel("Eigenvalue"); plt.legend()
savefig("parallel_analysis")

# %%
# ---------------------------------------------------------------- 4. FINAL FIT, BOOTSTRAPPED LOADINGS

K = cfg.N_FACTORS
F = [f"F{i + 1}" for i in range(K)]
ROTATION = "promax" if K > 1 else None   # rotation is undefined for a single factor
fa = FactorAnalyzer(n_factors=K, method="ml", rotation=ROTATION).fit(X)
L = pd.DataFrame(fa.loadings_, index=cols, columns=F)
variance, _, cumulative = fa.get_factor_variance()
print(f"{K} factors, cumulative variance {cumulative[-1]:.3f}")


def bootstrap_sd(X, ref):
    """SD of each loading over author resamples; factors aligned to ref by max |correlation|."""
    boots = []
    for _ in range(N_BOOT):
        Xb = X[rng.choice(len(X), size=len(X), replace=True)]
        if (Xb.std(axis=0) == 0).any():
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                warnings.filterwarnings("ignore", message=".*force_all_finite.*", category=FutureWarning)
                Lb = FactorAnalyzer(n_factors=K, method="ml", rotation=ROTATION).fit(Xb).loadings_
        except Exception:
            continue
        if not np.isfinite(Lb).all():
            continue
        aligned = []
        for j in range(K):
            r = [np.corrcoef(ref[:, j], Lb[:, c])[0, 1] for c in range(K)]
            b = int(np.argmax(np.abs(r)))
            aligned.append(Lb[:, b] * np.sign(r[b]))
        boots.append(np.column_stack(aligned))
    print(f"bootstrap: {len(boots)} of {N_BOOT} resamples valid")
    return np.array(boots).std(axis=0)


SD = pd.DataFrame(bootstrap_sd(X, fa.loadings_), index=cols, columns=F)
order = L.abs().idxmax(axis=1).sort_values(kind="stable").index
Ls, SDs = L.loc[order], SD.loc[order]

label_width = 0.085 * max(len(label(cfg, c)) for c in cols)   # inches for the y labels
plt.figure(figsize=(label_width + 1.4 * K + 0.5, 0.32 * len(cols) + 1), dpi=150)
ax = plt.gca()
sns.heatmap(Ls, cmap="RdGy_r", center=0, cbar=False, ax=ax)
for r, proxy in enumerate(order):
    for c, f in enumerate(F):
        v = Ls.at[proxy, f]
        if abs(v) < BLANKOUT:
            continue
        dark = abs(v) > 0.5
        ax.text(c + 0.5, r + 0.35, f"{v:.2f}", ha="center", va="center", fontsize=9,
                color="white" if dark else "black")
        ax.text(c + 0.5, r + 0.72, f"±{SDs.at[proxy, f]:.2f}", ha="center", va="center", fontsize=7,
                color="lightgray" if dark else "dimgray")


def bold_prefix(s):
    if ": " not in s:
        return s
    a, b = s.split(": ", 1)
    return r"$\bf{" + a.replace(" ", r"\ ") + r":}$ " + b


plt.yticks(np.arange(len(order)) + 0.5, [bold_prefix(label(cfg, c)) for c in order], rotation=0)
plt.xticks(np.arange(K) + 0.5, F, rotation=0)
savefig("loadings_heatmap")

phi = pd.DataFrame(fa.phi_, index=F, columns=F) if K > 1 else None
if phi is not None:
    print("factor correlations (promax):"); print(phi.round(3))

out = L.round(3).assign(uniqueness=fa.get_uniquenesses().round(3), label=[label(cfg, c) for c in cols])
out.to_csv(RESULTS / "fa_loadings.csv")
add_tex(out.loc[order].reset_index(drop=True)[["label"] + F + ["uniqueness"]],
        f"Factor loadings ({cfg.CORPUS.upper()}; ML{', promax' if K > 1 else ''}, {K} factor{'s' if K > 1 else ''}; $n = {len(A)}$ authors)"
        + ("; factor correlations: " + ", ".join(f"{a}--{b} = {phi.at[a, b]:.2f}"
                                                 for i, a in enumerate(F) for b in F[i + 1:]) if phi is not None else "")
        + ".", "tab:fa_loadings_" + cfg.CORPUS, float_format="%.2f")
print(f"wrote {TEX}, {RESULTS / 'fa_loadings.csv'} and figs/{cfg.CORPUS}/fa_*.pdf")
