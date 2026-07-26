import re
from collections import Counter

from config import NGRAM_MIN, NGRAM_MAX

STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would", "can",
    "could", "shall", "should", "may", "might", "must", "about", "into", "over",
    "after", "before", "between", "under", "above", "below", "this", "that",
    "these", "those", "it", "its", "my", "your", "his", "her", "our", "their",
    "no", "not", "nor", "very", "just", "then", "than", "also", "so", "such",
    "only", "each", "which", "what", "who", "whom", "when", "where", "why",
    "how", "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "too", "own", "same", "here", "there", "again",
    "further", "once", "because", "while", "since", "until", "although", "though",
    "even", "still", "yet", "already", "according", "due", "per", "via",
})


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text)
    return tokens


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOPWORDS]


def extract_key_terms(text: str) -> list[str]:
    tokens = tokenize(text)
    filtered = remove_stopwords(tokens)
    return [t for t in filtered if len(t) > 2]


def generate_ngrams(terms: list[str], n: int) -> set[str]:
    return {" ".join(terms[i:i + n]) for i in range(len(terms) - n + 1)}


def compute_fingerprint(text: str) -> dict:
    terms = extract_key_terms(text)
    ngram_sets = {}
    for n in range(NGRAM_MIN, NGRAM_MAX + 1):
        ngram_sets[f"ngram_{n}"] = sorted(generate_ngrams(terms, n))

    term_counts = Counter(terms)
    return {
        "terms": terms,
            "term_freqs": dict(term_counts),
        "ngram_2": ngram_sets["ngram_2"],
        "ngram_3": ngram_sets["ngram_3"],
    }
