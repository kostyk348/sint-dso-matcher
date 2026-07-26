import json
import uuid
from pathlib import Path

from config import INDEX_PATH
from dso.fingerprint import compute_fingerprint


class ProblemIndex:
    def __init__(self, path: str | None = None):
        self.path = Path(path or INDEX_PATH)
        self._data: dict[str, list[dict]] = {}
        self._load()

    def _load(self):
        if self.path.exists():
            with open(self.path) as f:
                self._data = json.load(f)
        else:
            self._data = {"domains": {}}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self._data, f, indent=2)

    def add_problem(self, domain: str, query: str, approach: str) -> dict:
        if domain not in self._data["domains"]:
            self._data["domains"][domain] = []
        fp = compute_fingerprint(query)
        entry = {
            "id": uuid.uuid4().hex[:12],
            "query": query,
            "approach": approach,
            "domain": domain,
            "fingerprint": fp,
        }
        self._data["domains"][domain].append(entry)
        self.save()
        return entry

    def get_domains(self) -> list[str]:
        return sorted(self._data["domains"].keys())

    def get_problems(self, domain: str | None = None) -> list[dict]:
        if domain:
            return self._data["domains"].get(domain, [])
        result = []
        for problems in self._data["domains"].values():
            result.extend(problems)
        return result

    def all_problems(self) -> list[dict]:
        return self.get_problems()

    def stats(self) -> dict:
        domains = self._data["domains"]
        total = sum(len(v) for v in domains.values())
        return {
            "domains": len(domains),
            "total_problems": total,
            "per_domain": {d: len(v) for d, v in domains.items()},
        }

    def compute_df(self) -> dict[str, int]:
        df: dict[str, int] = {}
        for problems in self._data["domains"].values():
            for entry in problems:
                terms = entry.get("fingerprint", {}).get("term_freqs", {})
                for term in terms:
                    df[term] = df.get(term, 0) + 1
        return df

    @property
    def total_docs(self) -> int:
        return sum(len(v) for v in self._data["domains"].values())
