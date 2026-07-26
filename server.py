#!/usr/bin/env python3
from mcp.server.fastmcp import FastMCP

from dso import matcher

mcp = FastMCP("DSO Deterministic Matcher")


@mcp.tool()
def dso_match(query: str, domain: str = "", k: int = 5) -> list[dict]:
    """Find top K similar past problems matching the query in the given domain."""
    return matcher.match(query, domain, k)


@mcp.tool()
def dso_vote(query: str, candidates_json: str) -> dict:
    """Each matched past problem votes on the best approach, weighted by similarity."""
    return matcher.vote(query, candidates_json)


@mcp.tool()
def dso_fingerprint(text: str) -> dict:
    """Generate a structural fingerprint hash of a problem."""
    return matcher.fingerprint(text)


@mcp.tool()
def dso_similarity(fp1: str, fp2: str) -> dict:
    """Compute similarity (0.0–1.0) between two JSON fingerprints."""
    return matcher.similarity(fp1, fp2)


@mcp.tool()
def dso_domains() -> list[str]:
    """List domains that have indexed problems."""
    return matcher.domains()


@mcp.tool()
def dso_matcher_stats() -> dict:
    """Return match statistics: domain count, problem count, per-domain breakdown."""
    return matcher.matcher_stats()


def main():
    mcp.run()


if __name__ == "__main__":
    main()
