"""Read the frozen answer pictures before opening the evaluation labels."""

from collections import Counter
from functools import lru_cache
import sys
from time import perf_counter
from research import read_stream_renderings as rend, emit_ilm_library as emitted
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write

BASE = emitted.located.BASE
LOCAL = emitted.located.LOCAL
NOTE = BASE / "interpretation.json"
READ = LOCAL / "interpretations.jsonl.gz"
ADDRESS = "74355a672ca1b2c57801b388eeb4989315215ceabc6db603ce81f688ce3176d8"
CODE = (
    "research/read_ilm_library.py",
    "research/read_stream_renderings.py",
    "research/read_stream_written_answers.py",
)


def bind(key):
    return dict(raw=key, interpretation=ADDRESS, program={f: sha(f) for f in CODE})


def verified(pin):
    if not __debug__ or sha(NOTE) != pin:
        raise ValueError("Original optical interpretation required")
    note = read(NOTE)
    key = note["bind"]["raw"]
    if bind(key) != note["bind"] or sha(READ) != note["readings"]:
        raise ValueError("Changed interpretation")
    registry, spec, saved, raw = emitted.authenticated(key)
    for packet, value in zip(emitted.ledger(raw, saved), load_rows(READ, note["readings"]), strict=True):
        assert all(packet[k] == value[k] for k in packet if k != "reply")
        x = packet["reply"] or {}
        for opt in ("reader", "unique"):
            a = value[opt]
            assert a["hash"] == x.get("answer") and a["stop"] == x.get("stop", "capacity")
    return registry, saved, note


def replay(registry, saved, freeze, spec, events):
    pages = rend.plan.Sources()
    reader = rend.pen.visual.Interpreter.load(spec["interpreter"])
    known = lru_cache(maxsize=16384)(pages.joint.known)
    text, ink = rend.raw.painter.standard()
    bank = rend.dictionary(text, ink.numpy())
    for j, (raw, answer) in enumerate(emitted.opened(registry, saved, freeze, pages)):
        counts = events[raw["arm"]]
        data = rend.prior.inspect(answer, reader, known)
        unique = rend.match(data, answer, bank, counts, require=True)
        counts.update(
            rows=1,
            lifted=data["lifted"],
            emitted=data["emissions"],
            uncertain=data["low"],
            pictures=len(data["images"]),
        )
        counts["stop_" + data["stop"]] += 1
        wire = raw.pop("reply") or {}
        assert data["hash"] == wire.get("answer") and data["stop"] == wire.get("stop", "capacity")
        if (j + 1) % 256 == 0:
            print("recovered", j + 1, flush=True)
        yield dict(**raw, reader=data, unique=unique)


def main(pin):
    t = perf_counter()
    root = rend.cpu()
    if NOTE.exists() or READ.exists():
        raise FileExistsError("Sealed interpretation")
    registry, spec, saved, freeze = emitted.authenticated(pin)
    anchor, control = rend.authenticated("address", ADDRESS)
    assert control == registry and anchor["bindings"]["predictions"] == emitted.located.SEARCH
    assert anchor["model"] == spec["model"]
    events = {k: Counter() for k in emitted.ARMS}
    digest = save_rows(READ, replay(registry, saved, freeze, spec, events))
    assert all(v["rows"] == 1024 for v in events.values())
    cost = rend.receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 1800
    write(NOTE, dict(bind=bind(pin), counts=events, readings=digest, cost=cost))
    print(sha(NOTE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
