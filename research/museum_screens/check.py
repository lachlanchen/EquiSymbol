"""Independent recount by source position, with direct extraction from the saved EQG layers."""

from collections import Counter, defaultdict
from hashlib import sha256
import math
import statistics
import sys
from zipfile import ZipFile
from PIL import Image
from rapidfuzz.distance import Levenshtein
from equisymbol.paired_stream import parts
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from research.open_reading.check import score
from research.open_reading import corpus as d
from . import study as s
from .study import c, book


def decode(blob, image, cuts):
    codec = lexicon()
    seen, read = (Carrier.receive(codec, value) for value in parts(blob))
    assert not seen.corrections and not read.corrections
    assert len(seen.ink) == len(read.ink) > 0
    if image is None:
        assert seen.ink.fingerprint == read.ink.fingerprint
    else:
        buf = image.tobytes()
        stride = 4 * image.width
        for cell, (x, y, right, bottom, _, _) in zip(seen.ink.cells, cuts, strict=True):
            assert (cell.width, cell.height) == (right - x, bottom - y)
            assert cell.rgba == b"".join(
                buf[i * stride + 4 * x : i * stride + 4 * right]
                for i in range(y, bottom)
            )
    return "".join(codec.known(x) or "\ufffc" for x in read.ink.cells)


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "check.py",
        book.R / "check.py",
        book.R / "corpus.py",
        c.check(s.path("result"), pin),
        *book.TILES,
        "equisymbol/paired_stream.py",
        "equisymbol/visible_reply.py",
    )
    report = s.read("result", pin)
    out = s.read("outputs", report["outputs"])
    inputs = s.read("reservation", out["reservation"])
    assert report["reservation"] == out["reservation"]
    raw = list(c.consume(s.W / "readings.jsonl.gz", out["files"]["readings.jsonl.gz"]))
    decisions = list(c.consume(s.A / "accuracy.jsonl.gz", report["items"]))
    assert len(raw) == 144 and len(decisions) == 192
    gold = c.read(s.W / "references.json", inputs["references"])
    addr = {x["id"]: x for x in inputs["sources"]}
    script = {a: [] for a in s.LANGS}
    for k in addr:
        script[k.split("-")[-1]].append(k)
    answers = {}
    edits = defaultdict(Counter)
    total = photo = emitted = 0
    with ZipFile(c.check(s.W / "packets.zip", out["files"]["packets.zip"])) as z:
        assert z.testzip() is None
        for i, x in enumerate(raw):
            case = inputs["sources"][i // 6]
            arm = ("screen", "typed", "exchange")[i % 3]
            key = case["id"]
            who = key
            if arm == "exchange":
                group = script[case["lang"]]
                who = group[(group.index(key) + 1) % 8]
            side = (i // 3) % 2
            assert (x["id"], x["source"], x["side"], x["arm"]) == (key, who, side, arm)
            txt = ""
            r = x["record"]
            if r:
                emitted += 1
                packet = z.read(x["packet"])
                assert sha256(packet).hexdigest() == r["eqr_sha256"]
                if x["repeat"]:
                    assert z.read(x["packet"][:-4] + ".reuse.eqr") == packet
                if arm != "typed":
                    with Image.open(
                        c.check(s.W / (who + ".png"), addr[who]["file"])
                    ) as p:
                        txt = decode(packet, p.convert("RGBA"), r["cuts"])
                    photo += len(txt)
                else:
                    txt = decode(packet, None, None)
                assert txt == r["text"]
                total += len(txt)
            answers[key, side, arm] = (txt, x)
            if arm == "screen" and side == 0:
                original = c.read(s.W / (key + ".json"), case["capture"])["region"][
                    "text"
                ]
                surface = r["page"]["text"] if r else ""
                for name, (p, q) in (
                    ("", (original, surface)),
                    (
                        "compact_",
                        tuple(d.clean(a).replace(" ", "") for a in (original, surface)),
                    ),
                ):
                    edits[case["lang"]][name + "chars"] += len(p)
                    edits[case["lang"]][name + "edits"] += len(
                        Levenshtein.editops(p, q)
                    )
    assert len(answers) == 144
    assert (total, photo, emitted, sum(r["repeat"] for r in raw)) == (
        report["marks"],
        report["photo_marks"],
        report["emitted"],
        report["reused"],
    )
    flat = {(r["id"], r["side"], r["arm"]): r for r in decisions}
    assert len(flat) == 192
    bins = defaultdict(Counter)
    delta = []
    for name, v in report["summary"].items():
        for field, value in edits[name].items():
            assert v["transcription"][field] == value
        for kind, g in v["arms"].items():
            hits = []
            for key in script[name]:
                for side in (0, 1):
                    [target] = [
                        r["answers"]
                        for r in gold
                        if r["id"] == key and r["side"] == side
                    ]
                    item = (key, side, kind)
                    text, raw_record = answers[
                        (key, 1 - side, "screen") if kind == "companion" else item
                    ]
                    ok, f = score(text, target, "en" if name == "en" else "zh")
                    obs = flat[item]
                    assert ok == obs["exact"] and obs["emitted"] == (
                        raw_record["record"] is not None
                    )
                    assert obs["repeat"] == raw_record["repeat"]
                    delta.append(abs(f - obs["f1"]))
                    hits.append((ok, f, obs["emitted"], obs["repeat"], obs["wall"]))
                    bins[kind][key.split("-")[0], side] += ok
            assert len(hits) == 16
            a, both, available, reopen, clock = zip(*hits)
            assert (
                sum(a) == g["exact"]
                and sum(a[n] * a[n + 1] for n in range(0, 16, 2)) == g["both"]
            )
            assert math.isclose(statistics.mean(both), g["f1"], abs_tol=1e-12)
            assert 16 - sum(available) == g["refused"] and sum(reopen) == g["reused"]
            assert statistics.median(clock) == g["median_s"]
            if kind != "screen":
                margin = [
                    flat[k, i, "screen"]["exact"] - flat[k, i, kind]["exact"]
                    for k in script[name]
                    for i in (0, 1)
                ]
                assert v["screen_advantage"][kind] == dict(
                    gains=margin.count(1), losses=margin.count(-1)
                )
        g = v["arms"]
        decision = (
            g["screen"]["exact"] >= 8
            and g["screen"]["both"] > 0
            and all(
                g["screen"]["exact"] > g[k]["exact"] for k in ("companion", "exchange")
            )
            and all(z["refused"] + z["reused"] == 16 for z in g.values())
        )
        assert decision == v["qualified"]
    for kind, group in bins.items():
        assert len(group) == 16
        assert {str(j): list(group.values()).count(j) for j in range(4)} == report[
            "across_scripts"
        ][kind]
    assert max(delta) < 1e-12
    s.finish(
        "check",
        t,
        b,
        result=pin,
        estimates=len(delta),
        max_f1_error=max(delta),
        emitted=emitted,
        marks=total,
        photo_marks=photo,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
