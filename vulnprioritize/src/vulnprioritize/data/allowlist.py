"""CPE allow-list for cloud-relevant selection (Section III-D)."""

from __future__ import annotations

import re
from pathlib import Path


class AllowList:
    def __init__(self, path: str | Path = "configs/allowlist_cpe.txt"):
        self.entries: list[tuple[str, str]] = []
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vendor, product = line.split(":", 1)
            self.entries.append((vendor.lower(), product.lower()))
        self._patterns = [
            re.compile(rf"cpe:2\.3:[aoh]:{re.escape(v)}:{re.escape(p)}:",
                       re.IGNORECASE)
            for v, p in self.entries
        ]

    def __len__(self) -> int:
        return len(self.entries)

    def matches(self, cpe_configs: list[dict]) -> bool:
        blob = " ".join(
            str(node) for cfg in cpe_configs for node in _flatten(cfg)
        )
        return any(p.search(blob) for p in self._patterns)


def _flatten(cfg: dict):
    if isinstance(cfg, dict):
        for v in cfg.values():
            if isinstance(v, (dict, list)):
                yield from _flatten(v)
            else:
                yield v
    elif isinstance(cfg, list):
        for v in cfg:
            yield from _flatten(v)