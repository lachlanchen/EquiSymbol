"""Read all emitted streams from both sealed archives before reference access."""

from collections import Counter
import sys
from zipfile import ZipFile
import torch
from equisymbol.visual_dialogue import (
    illustrated_reading as r,
    visible_subject as v,
    ink,
)
from research.pictured_catalogue.audit import VerifyInk, same
from research.visible_subject import audit
from . import study as s
from .study import c


def verify_output(out, expected, arm, put, book, caption, pic, direction):
    assert out["seconds"] > 0
    original = s.original_action(expected, "point" if arm == "local" else "joint")
    same(out["point"], original["point"])
    title = out["decision"]
    optical = expected["arms"]["point"]
    if optical["name"] or arm == "local":
        same(title, optical)
    if title["name"] is not None:
        assert title["source"] in {"open", "fixation"}
    letters = v.title_stream(title["name"])
    assert out["packet"] == (put(letters.payload) if letters else None)
    table, status = v.entry(book, letters)
    if not letters:
        status = title["reason"]
    assert status == out["status"]
    if arm == "local":
        same(
            out["direction"], r.unavailable() if table is None else direction.read(pic)
        )
        assert not out["general"]
    elif arm == "deferred":
        assert out["general"] == (optical["name"] is None or table is not None)
    else:
        assert arm == "joint" and out["general"]
    if not out["general"] and table is None:
        same(out["direction"], r.unavailable())
    else:
        assert isinstance(out["direction"]["reverse"], bool)
    if table is None:
        assert out["reply"] is None
    else:
        seq = v.chronology.write(
            table, v.chronology.observe(caption, table), out["direction"]["reverse"]
        )
        same(seq.trace(), out["reply"])
        assert put(seq.packet.payload) == out["reply"]["payload"]
        assert out["reply"]["marks"] == [table.rows[j - 1].ink.digest for j in seq.rows]
    return out["decision"] == original["decision"], s.endpoint(out) == s.endpoint(
        original
    )


def ledger(local, defer):
    a, b = s.load("local", local)
    d, e = s.load("deferred", defer)
    assert (
        a["verification"] == d["verification"]
        and a["fit"] == d["fit"]
        and a["source"] == d["source"]
    )
    assert a["model"]["components"]["order"] and d["model"]["components"]["backbone"]
    assert (
        d["model"]["components"]["order"] == 0
        and "backbone" not in a["model"]["components"]
    )
    for k in ("camera", "caption", "subject"):
        assert a["model"]["components"][k] == d["model"]["components"][k] > 0
    assert a["assets"]["alphabet"] == d["assets"]["alphabet"]
    assert a["totals"]["cases"] == d["totals"]["cases"]
    assert a["board"] == [] and len(d["board"]) == 3
    assert not any(b[k] != e[k] for k in b.keys() & e.keys())
    return a, d, b | e


def main(local, defer):
    t = s.begin("verified")
    torch.set_num_threads(1)
    a, d, bound = ledger(local, defer)
    _, release, _, _, cases, source, _ = s.inputs(a["verification"])
    assert a["totals"]["cases"] == len(cases) and a["fit"] == release["fit"]
    answers, _, _ = audit.files(release)
    control = c.consume(answers, release["files"][answers.name])
    cpu, small = s.records("local", a)
    gpu, large = s.records("deferred", d)
    bound.update(c.pins([s.R / "audit.py"]))
    _, caption, direction = r.optics(a["fit"], small=True)
    counts = {k: Counter() for k in r.TASKS}
    with ZipFile(small) as u, ZipFile(large) as w, ZipFile(
        source
    ) as z, v.volume.library() as book:
        local_ink = VerifyInk(u)
        full = VerifyInk(w)
        for i, (q, previous, x, y) in enumerate(
            zip(cases, control, cpu, gpu, strict=True)
        ):
            assert x["index"] == y["index"] == i
            assert all(x[k] == y[k] == previous[k] == value for k, value in q.items())
            expected = (
                ["deferred"]
                if i >= s.SAMPLE
                else (["deferred", "joint"] if i % 2 else ["joint", "deferred"])
            )
            assert (
                x["order"] == list(x["arms"]) == ["local"]
                and y["order"] == expected
                and sorted(expected) == sorted(y["arms"])
            )
            raw = z.read(q["png"] + ".png")
            pic = ink.photo(raw)
            assert c.digest(raw) == q["png"] and ink.visual_hash(pic) == q["rgb"]
            for task, record in (x["arms"] | y["arms"]).items():
                owner = local_ink if task == "local" else full
                same_decision, same_reply = verify_output(
                    record, previous, task, owner.put, book, caption, pic, direction
                )
                counts[task].update(
                    calls=1,
                    language_calls=int(record["general"]),
                    drawings=len((record["reply"] or {}).get("marks", [])),
                    proposals_equal=int(same_decision),
                    identical_visible=int(same_reply),
                )
            if i < s.SAMPLE:
                counts["deferred"]["matched_visible"] += int(
                    s.endpoint(y["arms"]["deferred"]) == s.endpoint(y["arms"]["joint"])
                )
            if (i + 1) % 128 == 0:
                print("checked", i + 1, round(c.cost(t)["wall_s"], 1), flush=True)
        local_ink.verify(a["totals"]["packets"])
        full.verify(d["totals"]["packets"])
    assert counts["joint"]["calls"] == s.SAMPLE and counts["local"]["calls"] == counts[
        "deferred"
    ]["calls"] == len(cases)
    s.publish(
        "verified",
        t,
        bound,
        local=local,
        deferred=defer,
        verification=a["verification"],
        checks=counts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
