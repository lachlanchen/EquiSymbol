"""Replay the exact public photographs, exercise the four routes and keep the actual drawings."""

from collections import defaultdict
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
import json
import torch
from equisymbol import read_history as public
from equisymbol.read_illustrated import invoke
from radial.ilm.tokens import vocabulary, lexicon
from equisymbol.visible_reply import Carrier
from research.follow_ink import machine
from research.pictured_catalogue.audit import same
from . import study as s, grade
from .study import c

OUT = s.A / "examples"


def panel(pin):
    recount, b = s.load("recount", pin)
    assert recount["passed"]
    scored, h = s.load("grade", recount["grade"])
    _, hs, record, _, _ = grade.closure(scored["seal"])
    assert hs.items() <= h.items() <= b.items()
    shots = {row["id"]: row for row in s.outputs("commons", record)}
    k = "commons-grade.jsonl.gz"
    marks = c.consume(s.W / k, scored["files"][k])
    full = defaultdict(list)
    for row in marks:
        full[row["ordinal"]].append(row["cross"]["complete"])
    assert set(full) == set(range(32)) and all(len(q) == 4 for q in full.values())
    picked = {"first": 0}
    for tag, flag in (("all_right", True), ("incomplete", False)):
        picked[tag] = next((x for x in sorted(full) if all(full[x]) == flag), None)
    return record, shots, picked, b


def users(question, raw, path):
    path.mkdir()
    text = question["wording"]
    packet = Carrier.make(lexicon(), s.ink.typeset(text))
    ids = vocabulary().encode(text)
    (path / "ask.png").write_bytes(raw)
    (path / "ask.eqg").write_bytes(packet.payload)
    (path / "tokens.json").write_text(
        json.dumps(dict(vocabulary="native", ids=ids)) + "\n"
    )
    (path / "text.txt").write_text(text + "\n")
    return dict(
        image=str(path / "ask.png"),
        text=text,
        glyphs=str(path / "ask.eqg"),
        tokens=str(path / "tokens.json"),
    )


def query(model, key, request, target, expected, archive):
    args = public.options(
        ["--policy", model.policy, "--" + key, request, "--out", str(target)]
    )
    before = perf_counter()
    target.parent.mkdir(exist_ok=True)
    reply = invoke(model, args)
    elapsed = perf_counter() - before
    y = c.read(target / "reply.json")
    for filename, pin in y["files"].items():
        c.check(target / filename, pin)
    bits = y.get("trace")
    if bits:
        packet = Carrier.receive(lexicon(), (target / "answer.eqg").read_bytes())
        marks = [m.digest for m in packet.ink.cells]
        assert marks == bits["marks"] and not packet.corrections
        assert reply["stop"] == bits["stop"] == "stop"
        for g, r in zip(packet.ink.cells, y["rows"], strict=True):
            raw = (target / r["original"]).read_bytes()
            assert g.original().tobytes() == s.ink.photo(raw).convert("RGBA").tobytes()
    name = y["title"]["name"]
    digest = s.ink.visual_hash(s.ink.photo((target / "question.png").read_bytes()))
    if key == "image":
        assert digest == expected["rgb"] and name == expected["name"]
        policy = "local" if model.policy == "local" else "cross"
        reverse = expected["methods"][policy]
        arch = expected["pages"][int(reverse)]
        same(arch["reply"], bits)
        if bits:
            assert reply["reverse"] == reverse
            assert archive.read(bits["payload"] + ".eqg") == (
                (target / "answer.eqg").read_bytes()
            )
        else:
            assert reply["reverse"] is None and not reply["language_model"]
    return dict(
        name=name,
        calls=reply["language_model"],
        elapsed=elapsed,
        status=reply["status"],
        question=digest,
        reverse=reply["reverse"],
        ink=bits and bits["payload"],
        count=len(y["rows"]),
        stop=reply["stop"],
    )


def group(policy, d, picked, shots, archive):
    records = {}
    tick = perf_counter()
    with public.net.opened(policy) as model:
        load = perf_counter() - tick
        parts = model.about
        for _, raw, q in s.public(model.book):
            rank = q["ordinal"]
            if rank not in picked.values():
                continue
            base = (
                f"{rank:02d}-" + q["language"] + ("-late" if q["reverse"] else "-early")
            )
            path = d / base
            if policy == "local":
                prompts = users(q, raw, path)
            else:
                prompts = {
                    "image": str(path / "ask.png"),
                    "text": q["wording"],
                    "tokens": str(path / "tokens.json"),
                    "glyphs": str(path / "ask.eqg"),
                }
            data = {}
            for k, v in prompts.items():
                if k != "image" and rank != 0:
                    continue
                data[k] = query(model, k, v, path / policy / k, shots[q["id"]], archive)
            assert not any(data[k]["calls"] for k in data) or policy == "deferred"
            if rank == 0:

                def result(key):
                    return {k: v for k, v in data[key].items() if k != "elapsed"}

                same(result("text"), result("tokens"))
                same(result("tokens"), result("glyphs"))
            records[base] = data
            print(policy, base, round(perf_counter() - tick, 2), flush=True)
    return dict(
        queries=records,
        parameters=parts["parameters"],
        components=parts["components"],
        load_s=load,
        elapsed=perf_counter() - tick,
    )


def main(pin):
    now = s.start("service", True)
    record, shots, picked, b = panel(pin)
    start = machine.sample(0)
    with ZipFile(s.W / "marks.zip") as z, TemporaryDirectory(dir=s.A) as tmp:
        d = s.Path(tmp) / "examples"
        d.mkdir()
        stats = {p: group(p, d, picked, shots, z) for p in ("local", "deferred")}
        finish = machine.sample(0)
        digests = {str(f.relative_to(d)): c.sha(f) for f in d.rglob("*") if f.is_file()}
        if OUT.exists():
            raise FileExistsError(str(OUT))
        d.rename(OUT)
    s.finish(
        "service",
        now,
        b,
        recount=pin,
        picked=picked,
        stats=stats,
        examples=digests,
        peak=torch.cuda.max_memory_allocated(),
        energy=dict(start=start, end=finish, joules=machine.consumed(start, finish)),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
