import math
from collections import Counter

from config import SIMILARITY_JACCARD_WEIGHT, SIMILARITY_TFIDF_WEIGHT


def jaccard_similarity(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def combined_jaccard(fp1: dict, fp2: dict) -> float:
    ngram_keys = [k for k in fp1 if k.startswith("ngram_")]
    if not ngram_keys:
        return 0.0
    scores = []
    for key in ngram_keys:
        s1 = set(fp1.get(key, []))
        s2 = set(fp2.get(key, []))
        scores.append(jaccard_similarity(s1, s2))
    return sum(scores) / len(scores)


def tfidf_similarity(fp1: dict, fp2: dict, df: dict[str, int] | None = None, total_docs: int = 1) -> float:
    tf1 = fp1.get("term_freqs", {})
    tf2 = fp2.get("term_freqs", {})
    if not tf1 or not tf2:
        return 0.0

    max_tf1 = max(tf1.values()) or 1
    max_tf2 = max(tf2.values()) or 1
    all_terms = set(tf1) | set(tf2)
    if not all_terms:
        return 0.0

    dot = 0.0
    norm1 = 0.0
    norm2 = 0.0
    for term in all_terms:
        idf = 1.0
        if df is not None:
            doc_count = df.get(term, 0)
            idf = math.log((total_docs + 1) / (doc_count + 1)) + 1.0
        w1 = (tf1.get(term, 0) / max_tf1) * idf
        w2 = (tf2.get(term, 0) / max_tf2) * idf
        dot += w1 * w2
        norm1 += w1 * w1
        norm2 += w2 * w2

    denom = math.sqrt(norm1) * math.sqrt(norm2)
    if denom == 0:
        return 0.0
    return dot / denom


def compute_similarity(fp1: dict, fp2: dict, df: dict[str, int] | None = None, total_docs: int = 1) -> float:
    jacc = combined_jaccard(fp1, fp2)
    tfidf = tfidf_similarity(fp1, fp2, df, total_docs)
    return SIMILARITY_JACCARD_WEIGHT * jacc + SIMILARITY_TFIDF_WEIGHT * tfidf
