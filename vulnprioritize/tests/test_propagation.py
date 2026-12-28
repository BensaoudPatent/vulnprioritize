from vulnprioritize.propagation.privilege import (
    CVSSVector, privilege_pre, privilege_post, is_network,
)
from vulnprioritize.propagation.graph import q, can_follow
import pytest


def test_privilege_pre_post():
    v = CVSSVector.from_string("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H")
    assert privilege_pre(v) == 0
    assert privilege_post(v) == 2
    assert is_network(v)

    v = CVSSVector.from_string("CVSS:3.1/AV:N/AC:H/PR:H/UI:R/S:U/C:N/I:N/A:N")
    assert privilege_pre(v) == 2
    assert privilege_post(v) == 0


def test_q_clamps():
    assert q({"epss": 0.0, "kev": False}) == pytest.approx(1e-4)
    assert q({"epss": 0.42, "kev": False}) == pytest.approx(0.42)
    assert q({"epss": 0.01, "kev": True}) == pytest.approx(1.0)


def test_edge_conditions():
    x = {"service": "db", "vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"}
    y = {"service": "web", "vector": "CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:N/A:N"}
    assert can_follow(x, y)  # 2 ≥ 1
    y2 = {"service": "web", "vector": "CVSS:3.1/AV:L/AC:L/PR:H/UI:N/S:U/C:H/I:H/A:H"}
    assert not can_follow(x, y2)  # not network vector