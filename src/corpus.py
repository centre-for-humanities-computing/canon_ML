"""
Shared loading and proxy helpers for both corpora (DE, DK). Corpus specifics live in
data/<corpus>/config.py; scripts pick the corpus with the CORPUS environment variable:

    CORPUS=dk python src/proxy_fa.py      (default: de)
"""
import importlib.util
import os
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist

ROOT = Path(__file__).resolve().parent.parent
REDUNDANT_R = 0.95   # binary proxies correlating above this at author level are merged


def load_config(corpus=None):
    corpus = corpus or os.environ.get("CORPUS", "de")
    path = ROOT / "data" / corpus / "config.py"
    spec = importlib.util.spec_from_file_location(f"config_{corpus}", path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    cfg.PROXY_COLS = [nfc(c) for c in cfg.PROXY_COLS]   # umlauts: one Unicode form everywhere
    cfg.COUNT_EXCLUDE = [nfc(c) for c in cfg.COUNT_EXCLUDE]
    return cfg


def nfc(s):
    return unicodedata.normalize("NFC", s)


def load_corpus(cfg):
    """One row per text: metadata, canon proxies (missing -> 0) and textual features."""
    if cfg.META_CSV:
        df = pd.read_csv(ROOT / cfg.META_CSV)
    else:
        from datasets import load_dataset
        ds = load_dataset(cfg.HF_REPO, revision=cfg.HF_REVISION)["train"]
        df = ds.remove_columns([c for c in ["text"] if c in ds.column_names]).to_pandas()
    df = df.drop(columns=[c for c in ["text"] if c in df.columns])
    df.columns = [nfc(c) for c in df.columns]
    for path in [cfg.FEATURES_PATH, getattr(cfg, "SENTIMENT_PATH", None)]:
        if path and (ROOT / path).exists():
            extra = pd.read_parquet(ROOT / path)
            df = df.merge(extra[[cfg.ID_COL] + [c for c in extra.columns if c not in df.columns]],
                          on=cfg.ID_COL, how="left")
    df[cfg.PROXY_COLS] = df[cfg.PROXY_COLS].fillna(0).astype(float)
    return df


def proxy_types(df, cols):
    """Binary = only takes the values 0/1; everything else is continuous."""
    binary = [c for c in cols if set(pd.unique(df[c])) <= {0.0, 1.0}]
    return binary, [c for c in cols if c not in binary]


def author_level(df, cfg, cols):
    """One row per author (proxies are author level; max is a safeguard for small inconsistencies)."""
    return df.groupby(cfg.AUTHOR_COL)[cols].max()


# ---------------------------------------------------------------- near-duplicate lists

def cochrans_q(B):
    """Cochran's Q for k related binary items (rows = cases): do they flag the same SHARE? (Q, p)."""
    B = np.asarray(B, dtype=int)
    k = B.shape[1]
    col_tot, row_tot, n_pos = B.sum(axis=0), B.sum(axis=1), B.sum()
    denom = k * n_pos - (row_tot ** 2).sum()
    if denom == 0:
        return 0.0, 1.0
    q = (k - 1) * (k * (col_tot ** 2).sum() - n_pos ** 2) / denom
    return q, chi2_dist.sf(q, k - 1)


def merge_near_duplicates(df, cfg, cols, threshold=REDUNDANT_R):
    """Merge binary proxies whose author-level phi exceeds threshold (connected components):
    merged column = 1 if the author is on ANY of the lists. Returns (df, new cols, table)."""
    binary, _ = proxy_types(df, cols)
    auth = author_level(df, cfg, binary)
    r = auth.corr()
    adj = (r.abs() > threshold) & ~np.eye(len(r), dtype=bool)
    seen, rows = set(), []
    cols = list(cols)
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
        group = [g for g in r.columns if g in comp]
        merged = " + ".join(group)
        df[merged] = df[group].max(axis=1)
        cols = [merged if x == group[0] else x for x in cols if x not in group[1:]]
        pair_r = [r.at[a, b] for i, a in enumerate(group) for b in group[i + 1:]]
        q, p = cochrans_q(auth[group])
        rows.append({"merged": "; ".join(cfg.proxy_label(g) for g in group),
                     "authors_flagged": " / ".join(str(int(auth[g].sum())) for g in group),
                     "min_phi": min(pair_r), "max_phi": max(pair_r),
                     "pct_authors_agree": 100 * (auth[group].nunique(axis=1) == 1).mean(),
                     "cochran_Q": q, "p": p})
    return df, cols, pd.DataFrame(rows)


def label(cfg, col):
    """Readable label; merged columns ('a + b') get the first list's label plus '(merged)'."""
    parts = col.split(" + ")
    return cfg.proxy_label(parts[0]) + (f" (+{len(parts) - 1} merged)" if len(parts) > 1 else "")


# ---------------------------------------------------------------- canon count

def canon_items(df, cfg):
    """Author-level 0/1 count items: near-duplicate lists merged; continuous proxies count 1 if
    the author is at or above the author mean; COUNT_EXCLUDE left out. Returns (df, items)."""
    cols = [c for c in cfg.PROXY_COLS if c not in cfg.COUNT_EXCLUDE]
    df, cols, _ = merge_near_duplicates(df, cfg, cols)
    binary, continuous = proxy_types(df, cols)
    auth = author_level(df, cfg, cols)
    items = auth[binary].copy()
    for c in continuous:
        items[c] = (auth[c] >= auth[c].mean()).astype(int)
    return df, items


def canon_count(df, cfg):
    """Per text: number of proxies listing its author ('n_proxies'), plus the items used."""
    df, items = canon_items(df, cfg)
    n = items.sum(axis=1).rename("n_proxies")
    df = df.drop(columns=[c for c in ["n_proxies"] if c in df.columns]).join(n, on=cfg.AUTHOR_COL)
    return df, list(items.columns)


def group_targets(df, cfg):
    """Per author: 0/1 per canon group in cfg.GROUPS (listed by >= min items of the group), plus
    the items of each group. Returns (author x group DataFrame, {group: items})."""
    _, items = canon_items(df, cfg)
    out, members = {}, {}
    for name, (patterns, k) in cfg.GROUPS.items():
        cols = [c for c in items.columns if any(p in c for p in patterns)]
        members[name] = cols
        out[name] = (items[cols].sum(axis=1) >= k).astype(int)
    return pd.DataFrame(out), members
