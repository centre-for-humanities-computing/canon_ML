# %%
"""
Appendix table of the canon proxies, one row per proxy:

    CORPUS=dk python src/proxy_table.py
    CORPUS=de python src/proxy_table.py

Columns: canon group (cfg.GROUPS), type (binary / continuous), authors listed (continuous: at or
above the author mean, as in the canon count), share of texts by those authors, FA loading(s)
from src/proxy_fa.py (run it first; proxies merged for the FA share the merged item's loading).

Outputs: results/<corpus>/proxy_table.tex, proxy_table.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import ROOT, author_level, label, load_config, load_corpus, proxy_types  # noqa: E402

cfg = load_config()
RESULTS = ROOT / "results" / cfg.CORPUS

df = cfg.text_sample(load_corpus(cfg))
cols = list(cfg.PROXY_COLS)
binary, continuous = proxy_types(df, cols)
auth = author_level(df, cfg, cols)
listed = auth.copy()
for c in continuous:
    listed[c] = (auth[c] >= auth[c].mean()).astype(int)
listed = listed > 0
text_listed = df[[cfg.AUTHOR_COL]].join(listed, on=cfg.AUTHOR_COL)

# FA loadings: a proxy merged in the FA (near-duplicate or FA_MERGES) gets the merged item's row
L = pd.read_csv(RESULTS / "fa_loadings.csv", index_col=0)
F = [c for c in L.columns if c.startswith("F")]
merged = {m: parts for m, (parts, _) in getattr(cfg, "FA_MERGES", {}).items()}
merged.update({m: m.split(" + ") for m in L.index if " + " in m})


def fa_row(col):
    if col in L.index:
        return L.loc[col, F]
    for m, parts in merged.items():
        if col in parts and m in L.index:
            return L.loc[m, F]
    return pd.Series(index=F, dtype=float)


def group(col):
    hits = [g for g, (patterns, _) in cfg.GROUPS.items() if any(p in col for p in patterns)]
    return hits[0] if hits else "--"


rows = []
for c in cols:
    rows.append({"Proxy": label(cfg, c), "Group": group(c),
                 "Type": "binary" if c in binary else "continuous",
                 "Authors": int(listed[c].sum()),
                 "Texts (%)": 100 * text_listed[c].mean(),
                 **fa_row(c).astype(float).round(2).to_dict(),
                 "Count": "no" if c in cfg.COUNT_EXCLUDE else "yes"})
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "proxy_table.csv", index=False)
print(table.to_string(index=False))

n_auth, n_text = df[cfg.AUTHOR_COL].nunique(), len(df)
caption = (f"{cfg.CORPUS.upper()} canon proxies ($n = {n_text:,}$ texts, {n_auth} authors). Authors: "
           "authors listed (continuous proxies: at or above the author mean, as in the canon count); "
           "Texts: share of texts by those authors; "
           + ("F1: loading on the single factor" if len(F) == 1 else "F1/F2: promax loadings")
           + " (ML factor analysis; proxies merged for the FA share one loading); Group: canon group "
             "used as a classification target.")
cols_out = ["Proxy", "Group", "Type", "Authors", "Texts (%)"] + F + (["Count"] if cfg.COUNT_EXCLUDE else [])
(RESULTS / "proxy_table.tex").write_text(
    table[cols_out].to_latex(index=False, float_format="%.1f", na_rep="--", longtable=len(table) > 30,
                             caption=caption, label=f"tab:{cfg.CORPUS}-proxies")
    .replace("_", r"\_"))
print(f"wrote {RESULTS / 'proxy_table.tex'}")
