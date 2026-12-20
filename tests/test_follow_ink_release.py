from types import SimpleNamespace

import pytest
from research.follow_ink import release as r


def fictional(monkeypatch):
    model = dict(
        page_update="write",
        adapter="ink",
        components={"adapter": 1},
        source="public",
        base="trunk",
        revision="r",
    )
    data = {
        "browser": dict(
            decision="d",
            edition="write",
            passed=True,
            hardware={"about": model},
            rows={f"case{i}": {"checks": {"identical": True}} for i in range(11)},
        ),
        "verification": dict(
            individual="d", result="r", freeze="p", sources="s", single=True
        ),
        "individual-result": dict(individual="i", passed=True, released="write"),
        "result": dict(freeze="p", decision={"eligible": "write"}),
        "individual": dict(freeze="p", selected="write", weight="ink"),
        "freeze": dict(weights=["w", "f"]),
        "write": dict(arm="write", weights="ink", parameters=1, bytes=4),
    }
    monkeypatch.setattr(r, "c", SimpleNamespace(read=lambda p, k: data[p.stem]))
    return data


def test_public_does_not_hide_a_wrong_reader(monkeypatch):
    data = fictional(monkeypatch)
    assert r.describe("b", "v")["sha256"] == "ink"
    data["individual"]["weight"] = "changed"
    with pytest.raises(ValueError, match="Unknown"):
        r.describe("b", "v")


def test_public_requires_a_complete_browser_check(monkeypatch):
    data = fictional(monkeypatch)
    data["browser"]["rows"]["case1"]["checks"]["identical"] = False
    with pytest.raises(ValueError, match="Browser"):
        r.describe("b", "v")
