# %%
"""
One flat CSV per corpus, ready to use directly, one row per text (the classifier sample):

    CORPUS=dk python src/export_corpus.py
    CORPUS=de python src/export_corpus.py

Both files have the same column layout, except for the proxy columns (each corpus has its own):

  metadata    text_id, author_id, author_name, author_last, title, year, scan_source, text_source
              (scan_source / text_source only exist for DK; empty for DE)
  proxies     the canon proxies AS COUNTED, author level, 0/1: near-duplicate lists merged into
              one column ("a + b + c"), proxies left out of the count (COUNT_EXCLUDE, e.g. DE
              historical Reclam) dropped, continuous proxies 1 at or above the author mean.
              So: sum of the proxy columns == n_proxies.
              For continuous proxies the raw value is also given, as <proxy>_raw.
  targets     n_proxies, education, scholarly, public (cfg.GROUPS), canon_distilled
              (n_proxies >= best threshold from src/canon_sweep.py)
  features    the 27 shared textual features under shared names, oriented the same way in both
              corpora: readability = difficulty (DK: LIX; DE: -Flesch reading ease)

Checks at the end: proxy sum == n_proxies, groups reproducible from the proxy columns, same
feature columns in both corpora, no missing feature values.

Output: results/<corpus>/corpus_<corpus>.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import ROOT, canon_items, group_targets, load_config, load_corpus, proxy_types  # noqa: E402
from rf import shared_features  # noqa: E402

cfg = load_config()
RESULTS = ROOT / "results" / cfg.CORPUS
FEATURES = shared_features()   # same list for both corpora (results/feature_check.csv)

full = load_corpus(cfg)
merged_df, items = canon_items(full, cfg)                 # author x proxy (0/1, as counted)
targets, members = group_targets(full, cfg)
targets.insert(0, "n_proxies", items.sum(axis=1))
best_n = int(pd.read_csv(RESULTS / "final_metrics.csv")["n"].iloc[0])
targets["canon_distilled"] = (targets["n_proxies"] >= best_n).astype(int)

_, continuous = proxy_types(full, list(items.columns))
raw = full.groupby(cfg.AUTHOR_COL)[continuous].max().add_suffix("_raw")
authors = items.join(raw).join(targets)

df = cfg.text_sample(full)
name_col = "author_name" if "author_name" in df.columns else "author"
meta = pd.DataFrame({
    "text_id": df[cfg.ID_COL], "author_id": df[cfg.AUTHOR_COL], "author_name": df[name_col],
    "author_last": df[cfg.AUTHOR_LABEL_COL], "title": df["title"], "year": df[cfg.YEAR_COL],
    "scan_source": df.get("scan_source"), "text_source": df.get("text_source")})
X = df[[cfg.FEATURES[k] for k in FEATURES]].set_axis(FEATURES, axis=1)
for k, sign in getattr(cfg, "FEATURE_SIGN", {}).items():
    X[k] = sign * X[k]

out = pd.concat([meta, df[[cfg.AUTHOR_COL]].join(authors, on=cfg.AUTHOR_COL).drop(columns=cfg.AUTHOR_COL), X],
                axis=1).reset_index(drop=True)

# ---------------------------------------------------------------- checks
proxy_cols = list(items.columns)
assert (out[proxy_cols].sum(axis=1) == out["n_proxies"]).all(), "proxy columns do not sum to n_proxies"
for g, (_, k) in cfg.GROUPS.items():
    assert ((out[members[g]].sum(axis=1) >= k).astype(int) == out[g]).all(), f"group {g} not reproducible"
assert list(out.columns[-len(FEATURES):]) == FEATURES and not out[FEATURES].isna().any().any()
assert out["author_id"].notna().all() and out["text_id"].is_unique

path = RESULTS / f"corpus_{cfg.CORPUS}.csv"
out.to_csv(path, index=False)
a = out.drop_duplicates("author_id")
print(f"wrote {path}: {len(out)} texts, {len(a)} authors, {len(proxy_cols)} proxy columns "
      f"({len(continuous)} continuous, + raw values), distilled n >= {best_n}, {len(FEATURES)} features")
print("canon authors:", {t: int(a[t].sum()) for t in targets.columns if t != "n_proxies"})
