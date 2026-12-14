# %%
"""
One flat CSV per corpus with everything the analyses use, one row per text:

    CORPUS=dk python src/export_corpus.py
    CORPUS=de python src/export_corpus.py

Columns
  - metadata: id, author id and name, title, year (+ scan/text source where the corpus has them)
  - canon proxies: the raw PROXY_COLS of the config (author level, 0 = not listed)
  - canon targets: n_proxies (canon count), the canon groups in cfg.GROUPS (0/1), and
    canon_distilled (n_proxies >= the best threshold from src/canon_sweep.py)
  - textual features: the FEATURES of the config under their SHARED names (sentence_length, ...,
    readability), so the DE and DK files have the same feature columns. readability is Flesch for
    DE (higher = easier) and LIX for DK (higher = harder).

Output: results/<corpus>/corpus_<corpus>.csv (texts in cfg.text_sample, i.e. the classifier sample)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import ROOT, canon_count, group_targets, load_config, load_corpus  # noqa: E402

cfg = load_config()
RESULTS = ROOT / "results" / cfg.CORPUS

full = load_corpus(cfg)
df, _ = canon_count(full, cfg)
targets, _ = group_targets(full, cfg)
best_n = int(pd.read_csv(RESULTS / "final_metrics.csv")["n"].iloc[0])
targets["canon_distilled"] = (df.groupby(cfg.AUTHOR_COL)["n_proxies"].first() >= best_n).astype(int)
df = cfg.text_sample(df).join(targets, on=cfg.AUTHOR_COL)

meta = [cfg.ID_COL, cfg.AUTHOR_COL, "author_name", cfg.AUTHOR_LABEL_COL, "title", cfg.YEAR_COL, "scan_source", "text_source"]
meta = [c for c in dict.fromkeys(meta) if c in df.columns]
features = {cfg.FEATURES[k]: k for k in cfg.FEATURES if cfg.FEATURES[k] in df.columns}

out = pd.concat([df[meta], df[cfg.PROXY_COLS], df[["n_proxies"] + list(targets)],
                 df[list(features)].rename(columns=features)], axis=1)
path = RESULTS / f"corpus_{cfg.CORPUS}.csv"
out.to_csv(path, index=False)
print(f"wrote {path}: {len(out)} texts, {out[cfg.AUTHOR_COL].nunique()} authors, "
      f"{len(cfg.PROXY_COLS)} proxies, {targets.shape[1]} targets (distilled: n >= {best_n}), {len(features)} features")
