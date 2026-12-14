"""
Corpus config: German prose (gXIXprose / sunset metadata).
Read by src/corpus.py; every corpus-specific choice lives here, the scripts stay generic.
Paths are relative to the repo root.
"""
import re

CORPUS = "de"

# ---------------------------------------------------------------- DATA
META_CSV = "data/de/sunset_metadata_1126_years.csv"   # metadata, canon proxies AND textual features
HF_REPO = None                                         # (DK loads from Hugging Face instead)
FEATURES_PATH = None                                   # features are columns of META_CSV

ID_COL = "filename"
AUTHOR_COL = "gnd"
AUTHOR_LABEL_COL = "auth_last"
YEAR_COL = "year_approx"


def text_sample(df):
    """Texts used for the classifier: features present, at least 500 words."""
    return df[df["wiener_sachtext_formel_variants_a"].notna() & (df["word_count_sunset"] >= 500)]


# ---------------------------------------------------------------- CANON PROXIES (all author level)
PROXY_COLS = (
    ["wikipedia_word_count_wikipedia_de", "wikipedia_cross_mentions_de"]
    + [f"auth_mention_{x}_readinglist" for x in [
        "LA Aachen 2018", "Aachen 2017/18", "Augsburg 2020", "FU Berlin o.J.", "Bochum o.J.",
        "Braunschweig o.J.", "Dortmund o.J.", "Mannheim o.J.", "Eichstätt-Ingolstadt 2007",
        "Frankfurt a.M. o.J.", "Gießen o.J.", "Göttingen o.J.", "Graz 2021", "Heidelberg 2017",
        "Hildesheim o.J.", "Innsbruck o.J.", "Innsbruck 2023", "Jena 2018", "Karlsruhe o.J.",
        "Koblenz o.J.", "Köln o.J.", "Lausanne o.J.", "Leipzig o.J.", "Lüneburg o.J.",
        "Luxemburg o.J.", "Magdeburg 2020", "München o.J.", "Oldenburg 2020", "Osnabrück o.J.",
        "Passau o.J.", "Potsdam 2022", "Saarland 2007", "Salzburg o.J.", "Stuttgart o.J.",
        "Stuttgart 2022", "Trier o.J.", "Tübingen o.J.", "Wien o.J.", "Wuppertal 2015",
        "Würzburg 2003/04", "Würzburg 2019", "Zürich 2013"]]
    + [f"auth_mention_{x}_nameregistry" for x in [
        "willems2014", "kremer_kilcher2015", "gnüg_möhrmann1999", "eke2005", "schmitz-emans2009",
        "willems2012a", "beutin_et_al2001", "willems2015", "bunzel2011", "fähnders2010",
        "rusterholz2007", "alt2011", "irsigler_orth2015", "willems2012b", "willems2012c",
        "buschmeier_kauffmann2010", "stoeckmann2011", "nusser1991", "niefanger2012",
        "dörr2007", "baasner2006"]]
    + ["auth_reclam_current", "auth_reclam_marquardt"]
)

# merges done before the factor analysis, on top of the automatic near-duplicate merge
# (name -> (columns, "sum" | "max")); none for DE
FA_MERGES = {}

# proxies left out of the canon count (but kept in the factor analysis):
# the historical Reclam list correlates weakly with everything else
COUNT_EXCLUDE = ["auth_reclam_marquardt"]

N_FACTORS = 2   # from the factor sweep + parallel analysis

# canon groups for src/classify.py: name -> (substrings of the count items, min. items).
# An author is positive if listed by at least min. items of the group (continuous proxies count
# 1 at or above the author mean, as in the canon count). Rules as in Emilie's paper.
GROUPS = {
    "education": (["_readinglist", "reclam_current"], 3),   # >= 3 reading lists (Reclam counts as one)
    "scholarly": (["_nameregistry"], 3),                    # >= 3 literary histories
    "public": (["wikipedia"], 2),                           # both Wikipedia measures >= mean
}

# proxy heatmap blocks: (label, substrings); first match wins
HEAT_GROUPS = [
    ("Wikipedia", ["wikipedia"]),
    ("Reading lists", ["_readinglist"]),
    ("Literary histories", ["registry"]),
    ("Reclam", ["reclam"]),
]


def _citation(key):
    """'schmitz-emans2009' -> 'Schmitz-Emans 2009', 'beutin_et_al2001' -> 'Beutin et al. 2001'."""
    m = re.fullmatch(r"(.+?)(\d{4}[a-z]?)", key)
    if not m:
        return key
    names, year = m.groups()
    parts = [p for p in names.split("_") if p]
    et_al = parts[-2:] == ["et", "al"]
    parts = [ "-".join(x.capitalize() for x in p.split("-")) for p in (parts[:-2] if et_al else parts)]
    who = f"{parts[0]} et al." if et_al else " and ".join(parts)
    return f"{who} {year}"


def proxy_label(col):
    """Readable label 'Type: name' for figures and tables."""
    c = col.replace("auth_mention_", "").replace("auth_", "")
    if c.endswith("_readinglist"):
        return "Reading list: " + c.replace("_readinglist", "").replace("o.J.", "n.d.")
    if c.endswith("_nameregistry"):
        return "Literary history: " + _citation(c.replace("_nameregistry", ""))
    if "wikipedia" in c:
        return "Wikipedia: " + c.replace("wikipedia_", "").replace("_de", "").replace("_", " ")
    if "reclam" in c:
        return "Reclam: " + c.replace("reclam_", "")
    return c.replace("_", " ")


# ---------------------------------------------------------------- TEXTUAL FEATURES
# shared name -> column in this corpus (None = not available). Same keys in data/dk/config.py.
FEATURES = {
    # length / syntax
    "sentence_length": "average_sentence_length",
    "word_length": "average_word_length",
    "mdd": "avg_mdd", "mdd_sd": "std_mdd", "ndd": "avg_ndd", "ndd_sd": "std_ndd",
    # lexical diversity
    "cttr": "CTTR", "mtld": "MTLD", "noun_ttr": "noun_ttr", "verb_ttr": "verb_ttr",
    "unigram_entropy": "unigram_entropy_normalized", "bigram_entropy": "bigram_entropy_normalized",
    # word classes / style
    "nominal_verb_ratio": "nominal_verb_ratio",
    "personal_pronoun_ratio": "personal_pronoun_ratio", "function_word_ratio": "function_word_ratio",
    "adjective_adverb_ratio": "adjective_adverb_ratio", "past_tense_ratio": "past_tense_ratio",
    "present_tense_ratio": "present_tense_ratio", "passive_ratio": "active_passive_ratio",
    "that_ratio": "dass_ratio",
    # readability: one language-specific measure per corpus (Flesch for German, LIX for Danish)
    "readability": "flesch_reading_ease",
    # sentiment (semantic projection)
    "sentiment_mean": "sentiment_avg", "sentiment_sd": "sentiment_std",
    "sentiment_start": "start_avg", "sentiment_end": "end_avg",
    "sentiment_end_diff": "end_mean_difference", "sentiment_apen": "approximate_entropy",
}

# features whose direction is flipped for cross-corpus comparison (Flesch: higher = EASIER;
# LIX in DK: higher = harder), so that "readability" means difficulty in both corpora
FEATURE_SIGN = {"readability": -1}
