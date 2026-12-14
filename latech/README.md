# LaTeCH reproducibility checks

Apply this additive directory at the root of centre-for-humanities-computing/canon_ML. The reference exports are from 9349bd99db2bdfa29945e3bf1cfc8212afc1044f. The original source and outputs stay in place. No corpus files are redistributed here.

Use Python 3.14 in an isolated environment from the repository root.

    python -m pip install -r latech/requirements.txt
    python latech/reproduce.py --quick
    python latech/reproduce.py --jobs 2
    python latech/figure.py

The quick run tests one full-size forest for each corpus and target plus all logistic models. The full command fits 200 forests and 600 logistic models. Both compare fold scores with the earlier export rerun to within 1e-8. Results go to latech/quick or latech/output. Use only output for manuscript tables. The last command builds latech/canon_thresholds.pdf from the original sweep logs, checking author counts and peak positions.

## Inputs and provenance

The existing src/canon_sweep.py and src/proxy_fa.py remain the sources for the threshold search, importance and factor analyses. This extension follows the forest settings in src/rf.py and the author-grouped approach of Emilie Sitter's German classifier. It uses the two aligned exports prepared by Pascale, preserving their readability coding and 27 named features. The earlier German-only feature set and exploratory profiles are excluded. The shared exports already include the four labels.

Each results/{de,dk}/corpus_LANG.csv is checked against inputs.json after normalizing CRLF. Each fold file has four blocks ordered by target in inputs.json. Within a block each line represents one repetition (StratifiedGroupKFold with five folds, shuffle enabled, seeds 421 through 425, grouped by author_id). Each digit is the test fold of one CSV row in export order. Both model families use those exact assignments within each target. Reordering the CSV invalidates the assignments. Keep updated benchmarks separate.

The reference CSVs contain the fold scores of the exported-data rerun. They do not reconstruct the original sweep partitions. The selected 600-tree high-count AUC differs between original and rerun (DE .702 vs .724, DK .645 vs .607). Check the original environment, author IDs, feature order and partitions with coauthors before choosing a primary run. The two Danish rankings differ. Treat peak selection as exploratory.
