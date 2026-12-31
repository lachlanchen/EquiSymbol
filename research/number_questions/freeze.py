"""Verify bytes, operands, decisions and application parity before any answer grading."""

from zipfile import ZipFile
import sys

from equisymbol import page_packets as pkt
from research.paragraph_arithmetic import seal as old
from . import study as s


def actions(record, bank, pictures):
    x = record["result"]
    if x["failure"]:
        assert record["trace"] is None
        return 0
    trace = record["trace"]
    old.verify(trace, pictures)
    out = x["strips"]["answer"]
    assert trace["answers"]["ordinary"]["output"]["packet"] == out["packet"]
    assert trace["answers"]["ordinary"]["operation"] == x["action"]
    for name in ("packet", "png", "framed"):
        if name in out:
            old.verify_blob(bank, out[name])
    received = pkt.Carrier.receive(pkt.lexicon(), bank.read(out["packet"]))
    pkt.runtime.verify(
        bank.read(out["packet"]), bank.read(out["png"]), out["boxes"], received.ink
    )
    assert not received.corrections and len(received.ink) == out["marks"]
    text = None if received.unidentified else "".join(received.characters)
    assert text == out["text"] == trace["answers"]["ordinary"]["output"]["text"]
    ingredients = trace["answers"]["ordinary"]["operands"]
    assert len(ingredients) == len(x["locations"])
    for site, logged in zip(x["locations"], ingredients, strict=True):
        assert (site["start"], site["stop"]) == (logged["start"], logged["stop"])
    return 1


def main(panel_pin, typed, pictured, times):
    t, b = s.start(
        "freeze",
        s.R / "freeze.py",
        s.prev.R / "seal.py",
        *[s.path(k) for k in ("panel", "typed", "pictured", "times")],
    )
    panel = s.signed("panel", panel_pin)
    comparison = s.signed("times", times)
    assert comparison["panel"] == panel_pin and comparison["pictures"] == pictured
    stats = {}
    for k, pin in zip(s.TYPES, [typed, pictured], strict=True):
        data = s.signed(k, pin)
        assert data["panel"] == panel_pin and data["weights"] == s.STATE
        fresh = ok = errors = 0
        incoming = list(s.rows(panel, "sources.gz"))
        with ZipFile(s.file(data, k + ".zip")) as bank:
            assert (
                len(set(bank.namelist())) == len(bank.namelist())
                and bank.testzip() is None
            )
            pics = old.Pictures(bank)
            for i, (request, x) in enumerate(
                zip(incoming, s.rows(data, k + ".gz"), strict=True)
            ):
                assert (
                    x["id"] == request["id"]
                    and i == request["i"] == x["i"]
                    and request["article"] == x["article"]
                )
                assert (x["comparison"] is not None) == (
                    i == 0
                    or i == 946
                    or incoming[i - 1]["article"] != x["article"]
                    or incoming[i + 1]["article"] != x["article"]
                )
                fresh += x["comparison"] is not None
                right = actions(x, bank, pics)
                ok += right
                errors += 1 - right
        assert (
            ok + errors == 947 and errors == data["failed"] and fresh == data["checks"]
        )
        stats[k] = dict(ok=ok, failed=errors, fresh=fresh)
    s.finish(
        "freeze",
        t,
        b,
        verified=True,
        views=dict(typed=typed, pictured=pictured),
        panel=panel_pin,
        clock=times,
        checks=stats,
        qualified=bool(comparison["complete"] and comparison["faster"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
