"""Algorithm 1: snapshot-frozen data collection."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from .nvd import NVDClient, NVDRecord
from .epss import EPSSClient
from .kev import KEVClient
from .allowlist import AllowList


@dataclass
class SnapshotRow:
    cve_id: str
    published: str
    description: str
    cpe_configs: list
    cvss_v3_base: float
    cvss_v3_vector: str
    epss: float
    percentile: float
    kev_at_tau: bool
    kev_date_added: str | None
    label: int  # 1 iff tau < dateAdded <= tau + H
    snapshot: str


def _add_months(date: datetime, months: int) -> datetime:
    y = date.year + (date.month + months - 1) // 12
    m = (date.month + months - 1) % 12 + 1
    d = min(date.day, 28)
    return datetime(y, m, d)


def build_snapshots(
    snapshots: list[str],
    horizon_months: int = 12,
    nvd: NVDClient | None = None,
    epss: EPSSClient | None = None,
    kev: KEVClient | None = None,
    allowlist: AllowList | None = None,
    out_dir: str | Path = "data/snapshots",
) -> dict[str, pd.DataFrame]:
    """
    For each snapshot τ:
      1. Download all CVEs published ≤ τ.
      2. Remove already-in-KEV at τ, missing CVSS v3.x, missing desc,
         rejected, duplicate.
      3. Filter by cloud-relevant allow-list.
      4. Attach EPSS / percentile as published on τ.
      5. Label y = 1 iff τ < dateAdded ≤ τ + H.
    """
    nvd = nvd or NVDClient()
    epss = epss or EPSSClient()
    kev = kev or KEVClient()
    allowlist = allowlist or AllowList()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kev_dates = kev.date_added()

    result: dict[str, pd.DataFrame] = {}
    for tau in snapshots:
        tau_dt = datetime.strptime(tau, "%Y-%m-%d")
        end_dt = _add_months(tau_dt, horizon_months)

        in_kev_at_tau = {c for c, d in kev_dates.items() if d <= tau}
        records: list[NVDRecord] = []
        seen: set[str] = set()
        for rec in nvd.iter_cves_published_before(tau):
            if rec.cve_id in seen:
                continue
            if rec.cve_id in in_kev_at_tau:
                continue
            if rec.cvss_v3_base is None or not rec.description:
                continue
            if rec.status.lower() == "rejected":
                continue
            if not allowlist.matches(rec.cpe_configs):
                continue
            seen.add(rec.cve_id)
            records.append(rec)

        epss_map = epss.score_at([r.cve_id for r in records], tau)

        rows: list[dict] = []
        for r in records:
            e = epss_map.get(r.cve_id)
            if e is None:
                continue
            d = kev_dates.get(r.cve_id)
            label = int(
                d is not None
                and tau < d <= end_dt.strftime("%Y-%m-%d")
            )
            rows.append(asdict(SnapshotRow(
                cve_id=r.cve_id,
                published=r.published,
                description=r.description,
                cpe_configs=r.cpe_configs,
                cvss_v3_base=r.cvss_v3_base,
                cvss_v3_vector=r.cvss_v3_vector or "",
                epss=e[0],
                percentile=e[1],
                kev_at_tau=False,
                kev_date_added=d,
                label=label,
                snapshot=tau,
            )))

        df = pd.DataFrame(rows)
        df.to_parquet(out_dir / f"snapshot-{tau}.parquet", index=False)
        result[tau] = df

        print(
            f"[{tau}] candidates={len(df):,} "
            f"positives={int(df['label'].sum()):,} "
            f"({100 * df['label'].mean():.1f}%)"
        )

    # manifest with acquisition timestamps and source versions
    manifest = {
        "snapshots": snapshots,
        "horizon_months": horizon_months,
        "allowlist_entries": len(allowlist),
        "generated_at": datetime.utcnow().isoformat(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return result