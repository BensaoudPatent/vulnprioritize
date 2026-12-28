"""CVSS-derived privilege transition (Eq. 9)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CVSSVector:
    AV: str | None = None
    AC: str | None = None
    PR: str | None = None
    UI: str | None = None
    S:  str | None = None
    C:  str | None = None
    I:  str | None = None
    A:  str | None = None

    @classmethod
    def from_string(cls, vector: str) -> "CVSSVector":
        if not vector or not vector.startswith("CVSS:3"):
            return cls()
        parts = vector.split("/")
        kv = dict(p.split(":") for p in parts[1:] if ":" in p)
        return cls(**{k.lower(): v for k, v in kv.items() if k.lower() in
                      {"av", "ac", "pr", "ui", "s", "c", "i", "a"}})

    def raw(self, key: str) -> str | None:
        return getattr(self, key.upper(), None)


def privilege_pre(v: CVSSVector) -> int:
    return {"N": 0, "L": 1, "H": 2}.get(v.raw("pr") or "N", 0)


def privilege_post(v: CVSSVector) -> int:
    s = v.raw("s")
    c = v.raw("c")
    i = v.raw("i")
    if s == "C" or (c == "H" and i == "H"):
        return 2
    if c == "H" or i == "H":
        return 1
    return 0


def is_network(v: CVSSVector) -> bool:
    return v.raw("av") == "N"