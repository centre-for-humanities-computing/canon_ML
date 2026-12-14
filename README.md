# Canon proxies and textual features: German (DE) and Danish (DK) prose

Same pipeline for both corpora; corpus specifics (data paths, proxy lists, feature names) live in
`data/<corpus>/config.py`. Pick the corpus with `CORPUS=de` or `CORPUS=dk` (default: `de`).
Run from the repo root; figures go to `figs/<corpus>/`, tables and CSVs to `results/<corpus>/`.

| Step | Script | What it does |
|---|---|---|
| 1 | `src/proxy_fa.py` | Factor analysis of the canon proxies (author level): near-duplicate lists merged, factor sweep, parallel analysis, bootstrapped loadings |
| 2 | `src/feature_check.py` | Which textual features both corpora share, and how similar their correlation structures are (runs both corpora at once) |
| 3 | `src/canon_sweep.py` | Distilled canon: author is canonical if listed by ≥ *n* proxies; sweeps *n*, picks the best by random-forest ROC-AUC, then permutation importance per feature and feature family |

Shared code: `src/corpus.py` (loading, proxy types, near-duplicate merging, canon count),
`src/factor_utils/` (factor sweep).

DK textual features come from `src/novel_features.py` (CPU, reads the DaCy shards in
`data/dk/memo_pos`); DK sentiment from `src/novel_sentiment.py` (GPU). DaCy tagging itself runs on
UCloud (see `~/Desktop/danish_pos_tagging`). The current DK features are provisional until the
retag (linebreak tokens in later-digitised novels); DK sentiment is not computed yet.
DK feature definitions follow the German extraction script (Emilie's `textual_metrics.py`):
ratios over all tokens incl. punctuation, CTTR/MTLD/entropies on lemmas, whitespace-word lengths,
same function-word set, nominal = NOUN + ADJ, *at* ratio per sentence, sentiment on corpus z-scores
(5% start/end windows, approximate entropy). Run `src/feature_check.py` before `src/canon_sweep.py`:
the sweep uses the features it finds in both corpora.

`src/export_corpus.py` writes `results/<corpus>/corpus_<corpus>.csv`: one row per text with
metadata, the canon proxies as counted (0/1; they sum to `n_proxies`), the canon targets and the
27 shared features (same names in both files; `readability` = difficulty in both). Use these for
any further analysis.

Earlier per-proxy DK models and the original per-corpus FA scripts are in `archive/`.

```
python src/proxy_fa.py              # DE
CORPUS=dk python src/proxy_fa.py    # DK
python src/feature_check.py
CORPUS=dk python src/canon_sweep.py
```
