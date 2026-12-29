"""Release decisions and role separation are properties of the public interface."""

from contextlib import contextmanager
import json
from types import SimpleNamespace
from threading import RLock

import pytest
from equisymbol.document_eye import specialist as site
from research.mark_transfer import delivery as testbed


def result():
    comparisons = {
        "image-ink",
        "field-ink",
        "field-image",
        "field-moved",
        "field-off",
        "field-other_q",
        "field-other_p",
    }
    return dict(
        summary={
            k: dict(normalized=n) for k, n in [("image", 4), ("field", 4), ("ink", 4)]
        },
        intervals={k: dict(lcs=dict(interval=[0.13, 0.34])) for k in comparisons},
        decision=dict(available="field"),
    )


def test_bounded_release():
    x = result()
    assert site.eligible(x) == "field"
    for k in x["intervals"]:
        if k == "image-ink":
            continue
        r = result()
        r["intervals"][k]["lcs"]["interval"][0] = 0
        with pytest.raises(ValueError):
            site.eligible(r)
        r["decision"]["available"] = "image"
        assert site.eligible(r) == "image"
        r["summary"]["image"]["normalized"] = 3
        r["decision"]["available"] = None
        assert site.eligible(r) is None


def test_external_digest_and_original_eye(tmp_path):
    eye = SimpleNamespace(stamp="retina")
    record = dict(
        report=result(),
        format=site.FORMAT,
        reader="retina",
        selected="field",
        budget=site.m.BUDGET,
        limit=site.m.LIMIT,
        weights=site.pages.sha(b"weights"),
    )
    manifest = json.dumps(record).encode()
    pin = site.pages.sha(manifest)
    f = tmp_path / "field.safetensors"
    f.write_bytes(b"weights")
    (tmp_path / site.FILE).write_bytes(manifest)
    assert site.package(tmp_path, pin, eye) == (record, b"weights")
    with pytest.raises(ValueError):
        site.package(tmp_path, "0" * 64, eye)
    with pytest.raises(ValueError):
        site.package(tmp_path, pin, SimpleNamespace(stamp="alien"))
    f.write_bytes(b"broken")
    with pytest.raises(ValueError):
        site.package(tmp_path, pin, eye)


def test_forward_exit(monkeypatch):
    in_flight = []

    @contextmanager
    def scope(application, name):
        in_flight.append(name)
        try:
            yield application
        finally:
            in_flight.pop()

    monkeypatch.setattr(site.reading_recipes, "writer", scope)
    language = SimpleNamespace(_lock=RLock(), _writers=SimpleNamespace(app=42))
    with pytest.raises(KeyError):
        with site.ink(language) as writer:
            assert writer == 42 and in_flight == ["ink"]
            raise KeyError("failed call")
    assert not in_flight
    language._writers = None
    with pytest.raises(RuntimeError):
        with site.ink(language):
            raise AssertionError


def test_replay_preserves_draw_order():
    stored = {k: k.encode() for k in testbed.w.CORE}
    response = dict.fromkeys(testbed.FIXED, "value")
    response.update(
        answer=dict(feedback=(4, 9), stop="close", valid=True),
        files={k: site.pages.sha(v) for k, v in stored.items()},
    )
    record = json.loads(json.dumps(response))
    assert all(testbed.integrity(response, stored, record).values())
    record["answer"]["feedback"].reverse()
    assert not testbed.integrity(response, stored, record)["feedback"]
    stored["written.eqg"] = b"changed"
    assert not testbed.integrity(response, stored, record)["written.eqg"]
