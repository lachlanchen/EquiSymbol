"""Check original images, all stopped packets, generation boundaries and the realized choice before joining references."""

from collections import Counter
from itertools import chain, permutations
import math
import sys
from zipfile import ZipFile
from safetensors.torch import load_file
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol import setup_reader, reading_switch as app, one_field
from research.named_drawings.study import money
from . import study as s, inputs
from .study import c


def steps(receipt):
    assert set(receipt["files"]) == {s.OUT, s.CARDS, "clock.jsonl.gz"}
    c.verify({s.WORK / f: h for f, h in receipt["files"].items()})
    return list(c.consume(s.WORK / s.OUT, receipt["files"][s.OUT]))


def sequence(doc, items):
    assert doc["queries"] == len(items) == (s.N + 4) * 3
    calls = items[doc["warm"] :]
    batches = list(s.blocks())
    records = list(c.consume(s.WORK / "clock.jsonl.gz", doc["files"]["clock.jsonl.gz"]))
    assert len(records) == doc["blocks"] == len(batches) * 3
    assert set(order for _, order, _ in batches) == set(permutations(s.ARMS))
    order = [x for _, _, b in batches for x in b]
    assert sorted(order) == list(range(s.N)) and doc["warm"] == 12
    for i, (block, arm, index) in enumerate(
        (k, r, j) for k, arms, cols in batches for r in arms for j in cols
    ):
        x = calls[i]
        assert (block, arm, index) == (x["block"], x["method"], x["index"]) and x[
            "ns"
        ] > 0
    previous = None
    for i, x in enumerate(records):
        k, order, indices = batches[i // 3]
        assert (
            x["position"] == i % 3
            and x["order"] == indices
            and x["block"] == k
            and x["method"] == order[i % 3]
        )
        times = sum(v["ns"] for v in calls[i * s.BATCH : (i + 1) * s.BATCH])
        assert 0 < times <= x["elapsed"]
        assert money(*x["boundary"]) == x["joules"]
        if previous:
            money(previous, x["boundary"][0])
        previous = x["boundary"][1]
    return calls, records


def identity(r):
    return {
        k: r[k]
        for k in (
            "engine",
            "stop",
            "text",
            "answer",
            "original",
            "region",
            "span",
            "ids",
        )
    }


def stage(route, native):
    if route["logit"] > 0:
        return "scan", "general"
    if native["stop"] == "rejected":
        return "rejected", "general"
    return "lines", "native"


def audit(rows, media, doc, items):
    from transformers import AutoTokenizer

    setup_reader.verify(setup_reader.base.ROOT)
    tokenizer = AutoTokenizer.from_pretrained(
        setup_reader.base.ROOT, local_files_only=True
    )
    calls, blocks = sequence(doc, items)
    by = {(x["index"], x["method"]): x for x in calls}
    assert len(by) == s.N * 3
    warm = items[:12]
    assert [(x["index"], x["method"]) for x in warm] == [
        (next(i for i, r in enumerate(rows) if r["family"] == g), a)
        for g in s.GROUPS
        for a in s.ARMS
    ]
    detector = one_field.Layout().eval()
    detector.load_state_dict(load_file(app.SELECTOR))
    choices = Counter()
    difference = Counter()
    drift = 0.0
    checked = Counter()
    at = {}
    for x in chain(warm, calls):
        at.setdefault(x["index"], []).append(x)
    artifacts = set()
    with ZipFile(s.WORK / s.CARDS) as bank:
        assert len(bank.infolist()) == len(set(bank.namelist())) == doc["packets"]

        def unpack(declared):
            if declared is None:
                return None
            raw = bank.read(declared["sha"])
            assert c.digest(raw) == declared["sha"]
            artifacts.add(declared["sha"])
            value = Carrier.receive(lexicon(), raw)
            assert app.card(value) == declared and value.corrections == 0
            checked["reads"] += 1
            return value

        for i, r in enumerate(rows):
            page = app.observe(media[r["page"]])
            q = app.observe(r["question"])
            qid = c.digest(q.marks.payload) if q.marks is not None else None
            measured = detector.measure(page.source)
            for entry in at[i]:
                label = entry["method"]
                assert entry["question_ink"] == qid
                o = entry["reply"]
                ink, strip = unpack(o["answer"]), unpack(o["original"])
                assert app.spelling(ink) == o["text"]
                if o["engine"] == "general":
                    assert strip is None and o["span"] is None and not o["region"]
                    ids = o["ids"]
                    eos = (151645, 151643)
                    assert 1 <= len(ids) <= 96 and not set(ids[:-1]).intersection(eos)
                    ended = ids[-1] in eos
                    assert o["stop"] == ("eos" if ended else "limit") and (
                        ended or len(ids) == 96
                    )
                    text = tokenizer.decode(
                        ids[:-1] if ended else ids,
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    assert (text or None) == o["text"]
                    assert o["details"]["images"] == (
                        2 if r["pictured"] or "<|" in r["question"] else 1
                    )
                    checked["generated"] += 1
                else:
                    assert o["engine"] == "native" and not o["ids"]
                    if o["stop"] == "rejected":
                        assert (
                            not ink
                            and not strip
                            and o["details"]["reason"] in app.CAMERA_LIMITS
                        )
                        checked["rejected"] += 1
                    else:
                        assert o["stop"] == "complete" and ink and strip
                        assert math.isfinite(o["details"]["probability"])
                        if o["span"] is None:
                            assert not o["region"] and o["answer"] == o["original"]
                            checked["bank"] += 1
                        else:
                            lo, hi = o["span"]
                            assert 0 <= lo < hi <= 4096 and len(
                                o["region"]
                            ) == hi - lo == len(ink.ink) == len(strip.ink)
                            for (a, b, u, v), mark in zip(
                                o["region"], strip.ink.cells, strict=True
                            ):
                                assert (
                                    0 <= a < u <= page.source.width
                                    and 0 <= b < v <= page.source.height
                                )
                                assert (mark.width, mark.height) == (u - a, v - b)
                                assert (
                                    mark.rgba
                                    == page.source.crop((a, b, u, v))
                                    .convert("RGBA")
                                    .tobytes()
                                )
                            checked["quoted"] += 1
                if label == "switch":
                    assert math.isfinite(entry["logit"])
                    drift = max(drift, abs(measured - entry["logit"]))
                    if entry["block"] < 0:
                        native = next(
                            x["reply"]
                            for x in warm
                            if x["index"] == i and x["method"] == "native"
                        )
                    else:
                        native = by[i, "native"]["reply"]
                    cause, agent = stage(entry, native)
                    assert entry["decision"] == cause and o["engine"] == agent
                    if entry["block"] >= 0:
                        choices[cause] += 1
                        difference["cpu_choice"] += int(
                            (measured > 0) != (entry["logit"] > 0)
                        )
                        diff = identity(o) != identity(by[i, agent]["reply"])
                        difference["records"] += int(diff)
                else:
                    assert (
                        o["engine"] == label
                        and entry["logit"] is None
                        and entry["decision"] == "fixed"
                    )
                if entry["block"] < 0:
                    difference["warmup"] += int(
                        identity(o) != identity(by[i, label]["reply"])
                    )
        assert artifacts == set(bank.namelist())
    return dict(
        choices=choices,
        checks=checked,
        differences=difference,
        cpu_detector_max_abs=drift,
        packets=len(artifacts),
        blocks=len(blocks),
    )


def main(pin):
    t, b = s.begin("seal", s.ROOT / "seal.py", c.check(s.file("emit"), pin))
    d = s.read("emit", pin)
    rows, media = inputs.locked(d["source"])
    items = steps(d)
    result = audit(rows, media, d, items)
    assert s.sign(items) == s.sign(steps(d))
    s.end("seal", t, b, source=d["source"], emission=pin, confirmed=True, **result)


if __name__ == "__main__":
    main(*sys.argv[1:])
