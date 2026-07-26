import random
import json

from config import DEFAULT_K
from dso.fingerprint import compute_fingerprint
from dso.similarity import compute_similarity
from dso.index import ProblemIndex


_index: ProblemIndex | None = None


def _get_index() -> ProblemIndex:
    global _index
    if _index is None:
        _index = ProblemIndex()
    return _index


def match(query: str, domain: str = "", k: int = DEFAULT_K) -> list[dict]:
    idx = _get_index()
    fp_q = compute_fingerprint(query)
    candidates = idx.get_problems(domain) if domain else idx.all_problems()
    if not candidates:
        return []

    df = idx.compute_df()
    total = idx.total_docs

    scored: list[tuple[float, dict]] = []
    for entry in candidates:
        fp_e = entry["fingerprint"]
        sim = compute_similarity(fp_q, fp_e, df, total)
        scored.append((sim, entry))

    scored.sort(key=lambda x: -x[0])
    top = scored[:k]

    return [
        {
            "id": entry["id"],
            "query": entry["query"],
            "approach": entry["approach"],
            "domain": entry["domain"],
            "similarity": round(sim, 4),
        }
        for sim, entry in top
    ]


def vote(query: str, candidates_json: str) -> dict:
    fp_q = compute_fingerprint(query)
    try:
        candidates = json.loads(candidates_json)
    except json.JSONDecodeError:
        return {"error": "invalid JSON", "votes": []}

    if not candidates:
        return {"error": "no candidates", "votes": []}

    idx = _get_index()
    df = idx.compute_df()
    total = idx.total_docs

    approach_votes: dict[str, float] = {}
    approach_details: dict[str, list] = {}

    for cand in candidates:
        if "fingerprint" not in cand:
            continue
        fp_c = cand["fingerprint"]
        sim = compute_similarity(fp_q, fp_c, df, total)
        approach = cand.get("approach", "unknown")
        approach_votes[approach] = approach_votes.get(approach, 0) + sim
        if approach not in approach_details:
            approach_details[approach] = []
        approach_details[approach].append({
            "id": cand.get("id", ""),
            "query": cand.get("query", ""),
            "similarity": round(sim, 4),
        })

    ranked = sorted(approach_votes.items(), key=lambda x: -x[1])
    total_weight = sum(w for _, w in ranked) or 1.0

    votes = [
        {
            "approach": approach,
            "weight": round(weight, 4),
            "confidence": round(weight / total_weight, 4),
            "supporting": approach_details[approach],
        }
        for approach, weight in ranked
    ]

    return {
        "winning_approach": votes[0]["approach"] if votes else None,
        "votes": votes,
    }


def fingerprint(text: str) -> dict:
    fp = compute_fingerprint(text)
    return {
        "text": text,
        "terms": fp["terms"],
        "term_count": len(fp["terms"]),
        "ngram_2_count": len(fp["ngram_2"]),
        "ngram_3_count": len(fp["ngram_3"]),
        "fingerprint": fp,
    }


def similarity(fp1_json: str, fp2_json: str) -> dict:
    try:
        fp1 = json.loads(fp1_json) if isinstance(fp1_json, str) else fp1_json
        fp2 = json.loads(fp2_json) if isinstance(fp2_json, str) else fp2_json
    except json.JSONDecodeError:
        return {"error": "invalid JSON", "similarity": 0.0}

    idx = _get_index()
    df = idx.compute_df()
    total = idx.total_docs
    sim = compute_similarity(fp1, fp2, df, total)
    return {"similarity": round(sim, 4)}


def domains() -> list[str]:
    idx = _get_index()
    return idx.get_domains()


def matcher_stats() -> dict:
    idx = _get_index()
    return idx.stats()
