"""Freeze both presentations, both selectors and every returned glyph before scoring."""

from collections import Counter, defaultdict
from zipfile import ZipFile
import sys
import numpy as np
import torch

from . import write as w
from .supervision import short, targets
from .train import c, HERE, PREVIOUS, SEED

RESULT = HERE / "result.json"
DELIVERY = ("strict", "identity", "relaxed", "occurs", "visual", "position")


def checked(blob, name, source, seen):
    meta = blob["selected_ink"][name]
    packet = meta["packet"]
    payload = source.read(packet + ".eqg")
    assert c.digest(payload) == packet
    seen.add(packet)
    return meta, payload


def matches(blob, archive, models, seen):
    reply = w.tx.output.replay(archive, blob, seen)
    assert reply.record()["visible"] == reply.displayed.ink.fingerprint
    readings = {}
    for name, model in models.items():
        meta, payload = checked(blob, name, archive, seen)
        loc, ink = w.cut.quote(model, reply.displayed)
        assert ink.payload == payload and ink.ink.fingerprint == meta["fingerprint"]
        assert loc == {k: meta[k] for k in loc}
        assert meta["seconds"] >= 0
        original = reply.displayed.ink
        part = original.cells[loc["start"] : loc["stop"]]
        assert part == ink.ink.cells
        if reply.complete:
            assert not ink.unidentified and len(original) == len(reply.text)
            assert reply.text[loc["start"] : loc["stop"]] == "".join(ink.characters)
            readings[name] = "".join(ink.characters)
    return readings


def collect(pin):
    pack = c.read(w.EMIT, pin)
    c.verify(pack["bindings"])
    models = w.readers(pack["training"])
    prev, items, pictures = w.panel(pack["issue"], pack["previous"])
    key = [(q["id"], q["frame"], p["selected"]) for q, p in items]
    assert c.digest(c.orjson.dumps(key)) == pack["projection"]
    assert pack["panels"] == prev["panels"] and pack["camera"] == prev["camera"]
    rows = c.consume(w.DEST / "answers.jsonl.gz", pack["files"]["answers.jsonl.gz"])
    seen = set()
    outcomes = []
    repeated = 0
    with ZipFile(pictures) as photos, ZipFile(
        c.check(w.DEST / "glyphs.zip", pack["files"]["glyphs.zip"])
    ) as z:
        for i, (r, (item, plan)) in enumerate(zip(rows, items, strict=True)):
            w.tx.frames.recover(photos, item)
            assert all(r[k] == item[k] for k in ("id", "view", "frame", "group"))
            assert tuple(r["order"]) == w.tx.order(i)
            assert set(r["turns"]) == set(w.tx.ORDER)
            for mode, o in r["turns"].items():
                assert o["plan"]["selected"] == (
                    plan["selected"] if mode == "choice" else "photo"
                )
                assert o["files"]["answer.eqg"] == o["packet"]
                assert o["files"]["decisions.eqg"] == o["marks"]
                assert o["limit"] == item["limit"]
                o["read"] = matches(o, z, models, seen)
            u, v = (r["turns"][k] for k in w.tx.ORDER)
            if v["plan"]["used"] == "photo":
                assert all(
                    u[k] == v[k]
                    for k in ("packet", "marks", "record", "position", "read")
                )
                repeated += 1
            outcomes.append(r)
        assert set(z.namelist()) == {s + ".eqg" for s in seen} and len(
            z.namelist()
        ) == len(seen)
    assert len(outcomes) == 672 and pack["calls"] == 1344
    return pack, outcomes, repeated


def clean_span(text, meta):
    if not text:
        return (None, None)
    a, b = meta["start"], meta["stop"]
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return (a, b)


def grade(group, call, ref):
    old = w.tx.learn.assess(group, call, ref)
    valid = old["valid"]
    raw = call["record"]["text"] or ""
    at = targets(raw, group, ref)
    record = dict(
        strict=old["hit"],
        relaxed=old["loose"],
        identity=bool(valid and short(raw, group, ref)),
        occurs=bool(valid and at),
    )
    errors = {}
    for k in w.METHODS:
        ok = valid and short(call["read"][k], group, ref)
        on = valid and clean_span(raw, call["selected_ink"][k]) in at
        reported = ok and on
        if not valid:
            reason = "invalid_or_incomplete"
        elif reported:
            reason = "hit"
        elif ok:
            reason = "cut_out_of_a_larger_unit"
        elif at:
            reason = "missed_occurrence"
        else:
            reason = "missing_value"
        errors[k] = reason
        record[k] = reported
    return record, errors


def interval(change, idx):
    values = change[idx].mean(1)
    return dict(
        delta=float(change.mean()),
        ci=np.quantile(values, [0.025, 0.975]).tolist(),
        wins=int((change == 1).sum()),
        losses=int((change == -1).sum()),
    )


def summary(rows, gold, templates, mode):
    assert len(rows) == 224
    grouped = defaultdict(list)
    timing = defaultdict(list)
    diagnostics = defaultdict(Counter)
    calls = []
    for r in rows:
        o = r["turns"][mode]
        hits, errors = grade(r["group"], o, gold[r["id"]])
        grouped[r["id"]].append([int(hits[k]) for k in DELIVERY])
        calls.append(o)
        for k in w.METHODS:
            diagnostics[k].update([errors[k]])
            timing[k].append(o["selected_ink"][k]["seconds"])
    h = np.array(list(grouped.values()))
    assert h.shape == (112, 2, len(DELIVERY))
    done = np.min(h, axis=1)
    idx = np.random.default_rng(SEED).integers(len(done), size=(10000, len(done)))
    pair = {
        k: interval(done[:, DELIVERY.index("visual")] - done[:, j], idx)
        for j, k in enumerate(DELIVERY)
        if k != "visual"
    }
    slots = np.array([templates[q] for q in grouped], bool)

    def summary_scores(arr):
        return dict(zip(DELIVERY, map(int, arr.sum(0)), strict=True))

    return dict(
        n=len(done),
        paired=pair,
        both=summary_scores(done),
        plain=summary_scores(h[:, 0]),
        second=summary_scores(h[:, 1]),
        overlapping=int(slots.sum()),
        without_overlap=summary_scores(done[~slots]),
        with_overlap=summary_scores(done[slots]),
        errors=diagnostics,
        close=Counter(o["record"]["stop"] for o in calls),
        paths=Counter(o["plan"]["used"] for o in calls),
        seconds=sum(o["seconds"] for o in calls),
        steps=sum(len(o["record"]["feedback"]) for o in calls),
        readout={
            k: dict(seconds=sum(a), median_s=float(np.median(a)))
            for k, a in timing.items()
        },
    )


def run(pin):
    tick = c.start()
    torch.set_num_threads(1)
    if RESULT.exists():
        raise FileExistsError(RESULT)
    pack, rows, repeated = collect(pin)
    # Complete image and answer closure above. No key needed to reproduce the output.
    panel = c.read(PREVIOUS / "selection.json", pack["panels"])
    templates = {
        r["id"]: r["masked"] for r in panel["items"] if r["id"].startswith("test/")
    }
    assert all(isinstance(templates[r["id"]], bool) for r in rows)
    gold = w.tx.learn.reference(
        "test", pack["panels"], dict(stage="held", camera=pack["camera"])
    )
    outputs = {}
    for m in w.tx.ORDER:
        outputs[m] = {
            g: summary([r for r in rows if r["group"] == g], gold, templates, m)
            for g in w.GROUPS
        }
    primary = outputs["choice"]
    use = all(
        r["paired"][k]["ci"][0] > 0
        for r in primary.values()
        for k in ("strict", "position")
    )
    hard = all(r["paired"]["relaxed"]["ci"][0] > -0.05 for r in primary.values())
    print(
        c.save(
            RESULT,
            dict(
                source=pin,
                training=pack["training"],
                scores=outputs,
                duplicate_photo_views=repeated,
                delivery=use,
                within_five_points=hard,
                seed=SEED,
                draws=10000,
                cost=c.cost(tick),
            ),
        )
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
