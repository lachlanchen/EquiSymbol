"""Reader-release guards and local transport. The full desks have separate receipts."""

from threading import Thread
from hashlib import sha256
from http.client import HTTPConnection
import json
import pytest
from equisymbol import quotes as app
from equisymbol.quotes.web import Desk


def tree(monkeypatch, where, mode, *, threshold=0.25, passed=False):
    base = "whole-intervals" if mode == "whole" else "empty-interval"
    monkeypatch.setattr(app, "EVIDENCE", where)

    def save(key, parent=base, **fields):
        p = where / parent / (key + ".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(stage=key, **fields)))
        return sha256(p.read_bytes()).hexdigest()

    scan = save("scan", "ink-span", state="eye")
    course = save("course", scan=scan)
    fit = save(
        "whole" if mode == "whole" else "fit", course=course, state="state", total=19
    )
    t = dict(empty=0.25, confidence=-1.0)
    policy = save("thresholds", thresholds=t, fit=fit, state="state")
    vision = save("vision", whole=fit, fit=fit, policy=policy, thresholds=t)
    closed = save("closed", vision=vision, closed=True)
    r = save("result", qualified=passed, closed=closed, fit=fit)
    q = save(
        "recount",
        qualified=passed,
        matched=True,
        result=r,
        thresholds=dict(t, empty=threshold),
    )
    monkeypatch.setitem(app.PINS, mode, q)
    return where / base


@pytest.mark.parametrize("reader", ["empty", "whole"])
def test_consistent_or_reject(monkeypatch, tmp_path, reader):
    folder = tree(monkeypatch, tmp_path, reader)
    with pytest.raises(ValueError, match="--study"):
        app.provenance(reader)
    rec = app.provenance(reader, True)
    assert rec["experimental"] and rec["visual"] == "eye" and rec["context"] == "state"
    assert rec["threshold"] == (0.25 if reader == "empty" else None)
    p = folder / "course.json"
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed record"):
        app.provenance(reader, True)


def test_policy_replay(monkeypatch, tmp_path):
    tree(monkeypatch, tmp_path, "empty", passed=True, threshold=-100)
    with pytest.raises(ValueError, match="abstention policy"):
        app.provenance("empty")
    tree(monkeypatch, tmp_path, "empty", passed=True)
    assert not app.provenance("empty")["experimental"]


def test_origin_and_scope():
    with Desk(None, {"reader": "whole"}, 0) as service:
        thread = Thread(target=service.serve_forever, daemon=True)
        thread.start()
        try:

            def get(path, method="GET", **headers):
                conn = HTTPConnection(service.host, timeout=5)
                try:
                    conn.request(method, path, headers=headers)
                    response = conn.getresponse()
                    assert response.getheader("Cache-Control") == "no-store"
                    return response.status, response.read()
                finally:
                    conn.close()

            assert get("/model") == (200, b'{"reader": "whole"}')
            for url in ["/", "/desk.js", "/desk.css"]:
                assert get(url + "?lang=en")[0] == 200
            assert get("/desk.html")[0] == 404
            assert get("/model", Host="wrong.example")[0] == 403
            assert (
                get(
                    "/read",
                    "POST",
                    **{
                        "Content-Type": "application/json",
                        "Origin": "https://remote.example",
                    },
                )[0]
                == 403
            )
            assert get("/../__init__.py")[0] == 404
        finally:
            service.shutdown()
            thread.join(timeout=5)
        assert not thread.is_alive()
