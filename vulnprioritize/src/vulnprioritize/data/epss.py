"""FIRST EPSS daily archive client.

We use the contemporaneous daily score for each snapshot date. The
EPSS model version changes over time; using the score published on the
snapshot date avoids hindsight (Section III-D).
"""

from __future__ import annotations

import gzip
import io
from pathlib import Path

import pandas as pd
import requests

EPSS_DAILY = "https://epss.cyentia.com/epss_scores-{date}.csv.gz"


class EPSSClient:
    def __init__(self, cache_dir: str | Path = "data/epss"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _local(self, date: str) -> Path:
        return self.cache_dir / f"epss-{date}.csv.gz"

    def daily(self, date: str) -> pd.DataFrame:
        """Return a DataFrame with columns [cve, epss, percentile]."""
        path = self._local(date)
        if not path.exists():
            url = EPSS_DAILY.format(date=date)
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            path.write_bytes(r.content)
        raw = gzip.decompress(path.read_bytes())
        # The file has a commented header line, e.g.
        #   #model_version:v2025.03.14,score_date:2025-03-14T00:00:00+0000
        text = raw.decode("utf-8")
        header = next(
            (ln for ln in text.splitlines() if ln.startswith("#")), ""
        )
        df = pd.read_csv(io.StringIO(text), comment="#")
        df.attrs["header"] = header
        return df

    def score_at(self, cve_ids: list[str], date: str) -> dict[str, tuple[float, float]]:
        """Map CVE -> (epss, percentile) as published on `date`."""
        df = self.daily(date)
        sub = df[df["cve"].isin(cve_ids)]
        return {
            row["cve"]: (float(row["epss"]), float(row["percentile"]))
            for _, row in sub.iterrows()
        }