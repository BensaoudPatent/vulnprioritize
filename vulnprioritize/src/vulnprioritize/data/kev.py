"""CISA KEV catalog client."""

from __future__ import annotations

import json
from pathlib import Path

import requests

KEV_URL = ("https://www.cisa.gov/sites/default/files/feeds/"
           "known_exploited_vulnerabilities.json")


class KEVClient:
    def __init__(self, cache_dir: str | Path = "data/kev"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def catalog(self) -> list[dict]:
        path = self.cache_dir / "kev.json"
        if not path.exists():
            r = requests.get(KEV_URL, timeout=120)
            r.raise_for_status()
            path.write_text(r.text)
        return json.loads(path.read_text())["vulnerabilities"]

    def date_added(self) -> dict[str, str]:
        """CVE -> dateAdded (YYYY-MM-DD)."""
        return {v["cveID"]: v["dateAdded"] for v in self.catalog()}

    def in_kev_by(self, date: str) -> set[str]:
        return {c for c, d in self.date_added().items() if d <= date}