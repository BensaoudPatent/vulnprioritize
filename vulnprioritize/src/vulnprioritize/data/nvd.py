"""NVD API v2 client.

The API returns CVSS, CPE and description fields.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import requests

NVD_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"


@dataclass
class NVDRecord:
    cve_id: str
    published: str
    status: str
    description: str
    cvss_v3_base: float | None
    cvss_v3_vector: str | None
    cpe_configs: list[dict] = field(default_factory=list)
    last_modified: str | None = None

    @classmethod
    def from_api(cls, item: dict) -> "NVDRecord":
        cve = item["cve"]
        cve_id = cve["id"]
        published = cve.get("published", "")
        status = cve.get("vulnStatus", "")
        descr = next(
            (d["value"] for d in cve.get("descriptions", []) if d["lang"] == "en"),
            "",
        )
        metrics = cve.get("metrics", {})
        v3 = None
        base = None
        vector = None
        for key in ("cvssMetricV31", "cvssMetricV30"):
            if key in metrics and metrics[key]:
                data = metrics[key][0]["cvssData"]
                base = data.get("baseScore")
                vector = data.get("vectorString")
                v3 = key
                break
        return cls(
            cve_id=cve_id,
            published=published,
            status=status,
            description=descr,
            cvss_v3_base=base,
            cvss_v3_vector=vector,
            cpe_configs=cve.get("configurations", []),
            last_modified=cve.get("lastModified"),
        )


class NVDClient:
    def __init__(self, cache_dir: str | Path = "data/nvd",
                 api_key: str | None = None, pause: float = 6.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_key = api_key
        self.pause = pause
        self.session = requests.Session()
        if api_key:
            self.session.headers["apiKey"] = api_key

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _get(self, params: dict[str, Any]) -> dict:
        key = "_".join(f"{k}={v}" for k, v in sorted(params.items()))[:200]
        key = key.replace("/", "_").replace(":", "_")
        path = self._cache_path(key)
        if path.exists():
            return json.loads(path.read_text())
        if self.api_key is None:
            time.sleep(self.pause)  # public rate limit
        r = self.session.get(NVD_URL, params=params, timeout=120)
        r.raise_for_status()
        data = r.json()
        path.write_text(json.dumps(data))
        return data

    def iter_cves_published_before(self, date: str) -> Iterator[NVDRecord]:
        """Yield all CVEs published on or before `date` (YYYY-MM-DD)."""
        params = {"pubEndDate": f"{date}T23:59:59.999", "resultsPerPage": 2000}
        start = 0
        while True:
            params["startIndex"] = start
            data = self._get(params)
            vulns = data.get("vulnerabilities", [])
            if not vulns:
                break
            for item in vulns:
                yield NVDRecord.from_api(item)
            start += len(vulns)
            if start >= data.get("totalResults", 0):
                break

    def iter_cves_by_id(self, cve_ids: list[str]) -> Iterator[NVDRecord]:
        for cid in cve_ids:
            data = self._get({"cveId": cid})
            for item in data.get("vulnerabilities", []):
                yield NVDRecord.from_api(item)