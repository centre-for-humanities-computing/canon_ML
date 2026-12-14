"""
Corpus config: Danish novels (MeMo, chcaa/memo_enriched).
Read by src/corpus.py; every corpus-specific choice lives here, the scripts stay generic.
Paths are relative to the repo root.

NOTE: the textual features are provisional until the DaCy retag on UCloud (linebreak tokens
in 317 later-digitised novels leak into NDD / sentence length), and sentiment is not computed
yet (src/novel_sentiment.py, GPU).
"""
import re

CORPUS = "dk"

# ---------------------------------------------------------------- DATA
META_CSV = None
HF_REPO = "chcaa/memo_enriched"
HF_REVISION = None
FEATURES_PATH = "data/dk/features/novel_features.parquet"      # src/novel_features.py
SENTIMENT_PATH = "data/dk/sentiment/novel_sentiment.parquet"   # src/novel_sentiment.py (not run yet)

ID_COL = "filename"
AUTHOR_COL = "author_id"
AUTHOR_LABEL_COL = "auth_last"
YEAR_COL = "year"


def text_sample(df):
    """Texts used for the classifier: those with textual features."""
    return df[df["avg_sentlen"].notna()]


# ---------------------------------------------------------------- CANON PROXIES (author level)
# Title-level proxies (title_mention_*) are left out, so that DK and DE both work with
# author-level proxies only.
# As for DE, only the national-language Wikipedia is used (English-Wikipedia word counts have
# extreme outliers and produce Heywood cases); Lex (Danish encyclopedia) is the DK addition.
PROXY_COLS = [
    "wordcount_main_text_lex_auth", "lex_author_mentioned_in_other_authorpage",
    "wordcount_wikipedia_da_auth", "wikipedia_da_author_mentioned_in_other_authorpage",
    "auth_mention_lithåndb_nameregistry", "auth_mention_littveje_nameregistry",
    "auth_mention_litt_find_nameregistry", "auth_mention_littmøn_nameregistry",
    "auth_mention_littgenveje_nameregistry", "auth_mention_bruglitt_nameregistry",
    "auth_mention_medtiden_nameregistry", "auth_mention_litt_intro_nameregistry",
    "auth_mention_trane_nameregistry", "auth_mention_håndb_nameregistry",
    "auth_mention_rød_dan_lithis_nameregistry", "auth_mention_grøn_dan_lithis_nameregistry",
    "auth_mention_rød_dan_lithis_titleregistry",
    "canon_culture_authors", "canon_educational_2025", "canon_educational_2004",
    "author_mention_dsl_classic",
]

# merges done before the factor analysis only (the canon count keeps the lists separate):
# the three national canon lists correlate at r = .74-.87 and become one 0/1 item "on any
# national canon list" (as a 0-3 count, or kept separate, they produce Heywood cases)
FA_MERGES = {
    "canon_list_any": (["canon_culture_authors", "canon_educational_2004", "canon_educational_2025"], "max"),
}

COUNT_EXCLUDE = []

# Only the 1-factor solution is proper: 2 and 4 factors give Heywood cases whatever is done with
# the national canon lists; 3 factors are borderline (min. uniqueness .04). DK: one general factor.
N_FACTORS = 1

# canon groups for src/classify.py: name -> (substrings of the count items, min. items); see DE.
# Education has few positives (26 authors are on any national canon list or DSL classics).
GROUPS = {
    "education": (["canon_culture", "canon_educational", "dsl_classic"], 1),
    "scholarly": (["registry"], 3),                         # >= 3 literary histories
    "public": (["lex", "wikipedia"], 3),                    # >= 3 of the 4 Lex/Wikipedia measures
}

HEAT_GROUPS = [
    ("Lex", ["lex"]),
    ("Wikipedia", ["wiki"]),
    ("Literary histories", ["registry"]),
    ("Canon lists", ["canon", "dsl"]),
]


def proxy_label(col):
    """Readable label 'Type: name' for figures and tables."""
    if "registry" in col:
        name = re.sub(r"^auth_mention_|_(name|title)registry$", "", col)
        return f"Literary history: {name}" + (" (title reg.)" if col.endswith("titleregistry") else "")
    nice = {"wordcount_main_text_lex_auth": "Lex: article length",
            "lex_author_mentioned_in_other_authorpage": "Lex: cross-mentions",
            "wordcount_wikipedia_da_auth": "Wikipedia: article length",
            "wikipedia_da_author_mentioned_in_other_authorpage": "Wikipedia: cross-mentions"}
    if col in nice:
        return nice[col]
    if "dsl" in col:
        return "Canon list: DSL classics"
    if col == "canon_list_any":
        return "Canon list: any national canon list"
    if "canon" in col:
        return "Canon list: " + col.replace("canon_", "").replace("_", " ")
    return col.replace("_", " ")


# ---------------------------------------------------------------- TEXTUAL FEATURES
# shared name -> column in this corpus (None = not available). Same keys in data/de/config.py.
FEATURES = {
    "sentence_length": "avg_sentlen",
    "word_length": "avg_wordlen",
    "mdd": "avg_mdd", "mdd_sd": "std_mdd", "ndd": "avg_ndd", "ndd_sd": "std_ndd",
    "cttr": "cttr", "mtld": "mtld", "noun_ttr": "noun_ttr", "verb_ttr": "verb_ttr",
    "unigram_entropy": "unigram_entropy_normalized", "bigram_entropy": "bigram_entropy_normalized",
    "nominal_verb_ratio": "nominal_verb_ratio",
    "personal_pronoun_ratio": "personal_pronoun_ratio", "function_word_ratio": "function_word_ratio",
    "adjective_adverb_ratio": "adjective_adverb_ratio", "past_tense_ratio": "past_tense_ratio",
    "present_tense_ratio": "present_tense_ratio", "passive_ratio": "passive_ratio",
    "that_ratio": "that_ratio",
    "readability": "lix",
    "sentiment_mean": "sentiment_avg", "sentiment_sd": "sentiment_std",
    "sentiment_start": "start_avg", "sentiment_end": "end_avg",
    "sentiment_end_diff": "end_mean_difference", "sentiment_apen": "approximate_entropy",
}
