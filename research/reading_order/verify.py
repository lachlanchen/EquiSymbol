"""Check the images, the two paths through the glyphs and the saved address map."""

from collections import Counter
from io import BytesIO
import sys
from zipfile import ZipFile
from PIL import Image
from radial.ilm.tokens import lexicon
from equisymbol.paired_stream import PairedStrip
from equisymbol.ink_translation import addresses as a
from . import study as s, reserve as r, emit
from .study import c, fitted as fi


def crop(raw, record, pair, stats):
    assert c.digest(raw) and record["kind"] == "read"
    d = record["detail"]
    with Image.open(BytesIO(raw)) as image:
        page = image.convert("RGBA")
    assert len(d["cuts"]) == len(pair)
    for mark, rect in zip(pair.original.cells, d["cuts"], strict=True):
        x, y, u, v = rect[:4]
        assert 0 <= x < u <= page.width and 0 <= y < v <= page.height
        assert (u - x, v - y) == (mark.width, mark.height)
        assert page.crop((x, y, u, v)).tobytes() == mark.rgba
        stats["input_marks"] += 1


def writing(src, record, pairs, ink, counts):
    out = record["detail"]
    assert out["input_sha256"] == src["packet"]
    if "error" in out:
        return
    assert src["packet"] and out["output_sha256"] == record["packet"]
    obs = pairs[src["packet"]].reading
    offsets = out["source_cells"]
    assert len(offsets) == out["source_marks"] and len(set(offsets)) == len(offsets)
    assert (
        offsets == sorted(offsets) and offsets[0] >= 0 and offsets[-1] < len(obs.cells)
    )
    source = ink.english(obs)
    assert (
        bytes(ink.ascii.get(a.pixels(obs.cells[n]), a.LOST) for n in offsets) == source
    )
    if record["packet"]:
        w = pairs[record["packet"]]
        assert w.reading == w.original
        decisions = [ink.address(g) for g in w.reading.cells]
    else:
        decisions = []
    assert len(decisions) == len(out["provenance"]) == out["glyphs"]
    prior = filled = 0
    for j, part in enumerate(out["parts"]):
        lo, hi = part["source_marks"]
        i, k = part["target_marks"]
        assert prior <= lo < hi <= len(source) and not source[prior:lo].strip()
        assert i == filled and i <= k <= len(decisions)
        assert part["empty"] == (not record["text"][i:k].strip())
        assert part["edits"] == 0
        if part["stop"] == "eos":
            assert (
                part["end_action"]["written"]
                == part["end_action"]["proposed"]
                == a.STOP
            )
            counts["stops"] += 1
        else:
            assert part["stop"] == "limit" and part["end_action"] is None
            counts["caps"] += 1
        for idx in range(i, k):
            trace = out["provenance"][idx]
            assert (
                trace["index"] == idx
                and trace["written"] == trace["proposed"] == decisions[idx]
            )
            assert (
                abs(sum(v[1] for v in trace["source"]) - trace["source_share"]) < 1e-9
            )
            g = (
                trace["generator_probability"]
                * (1 - trace["gate"])
                / trace["probability"]
            )
            assert abs(g + trace["source_share"] - 1) < 3e-5
            for at, weight in trace["source"]:
                assert offsets[lo] <= at <= offsets[hi - 1] and weight > 0
                assert ink.address(obs.cells[at]) == decisions[idx]
                counts["routes"] += 1
        filled, prior = k, hi
        counts["sections"] += 1
    assert filled == len(decisions) and not source[prior:].strip()
    assert out["complete"] == all(
        p["stop"] == "eos" and not p["empty"] for p in out["parts"]
    )
    assert record["complete"] == bool(
        src["complete"]
        and record["packet"]
        and record["text"].strip()
        and out["complete"]
    )
    counts["written"] += filled


def answer(page, question, reply, pairs, stats, original=None):
    d = reply["detail"]
    assert (
        d["page_packet"] == page["packet"]
        and d["question_packet"] == question["packet"]
    )
    if not reply["packet"]:
        return
    i, k = d["bounds"]
    assert 0 <= i < k <= len(pairs[page["packet"]])
    assert (
        d["page"]["text"] == page["text"] and d["question"]["text"] == question["text"]
    )
    assert pairs[page["packet"]].select(i, k) == pairs[reply["packet"]]
    assert reply["complete"] == bool(
        page["complete"] and question["complete"] and reply["text"].strip()
    )
    stats["quoted"] += k - i
    if original is not None:
        t = page["detail"]
        assert d["writer_source"] == original["packet"]
        original = pairs[original["packet"]]
        projected = []
        for idx in range(i, k):
            (n,) = tuple(
                n
                for n, v in enumerate(t["parts"])
                if v["target_marks"][0] <= idx < v["target_marks"][1]
            )
            projected.append(n)
        matches = d["contexts"]
        assert list(dict.fromkeys(projected)) == [p["section"] for p in matches]
        assert projected == [
            p["section"] for p in matches for _ in range(*p["question_hit"])
        ]
        z = i
        for ctx in matches:
            n = ctx["section"]
            part = t["parts"][n]
            assert part["target_marks"] == ctx["written"]
            x, y = part["source_marks"]
            lo, hi = t["source_cells"][x], t["source_cells"][y - 1] + 1
            assert [lo, hi] == ctx["source"]
            cut = original.select(lo, hi)
            assert (ctx["ink"], ctx["proposed"]) == (
                cut.original.fingerprint,
                cut.reading.fingerprint,
            )
            assert ctx["question_hit"][0] == z
            z = ctx["question_hit"][1]
        assert z == k
        stats["context_links"] += len(matches)
        stats["intersections"] += int(len(matches) > 1)


def visit(row, rec, grand, images, files, seen, stats, out, ink):
    assert rec["group"] == row["group"]
    items = rec["outcomes"]
    pairs = {}
    codec = lexicon()
    for tag, item in items.items():
        key = item["packet"]
        if not key:
            assert item["text"] == "" and not item["complete"]
            continue
        if key not in pairs:
            value = files.read(key + ".eqr")
            assert c.digest(value) == key
            pairs[key] = PairedStrip.loads(value)
            seen.add(key)
        pair = pairs[key]
        assert (
            "".join(codec.known(p) or "\ufffc" for p in pair.reading.cells)
            == item["text"]
        )
        d = item["detail"]
        if item["kind"] == "write":
            assert d["weights"] == out["spec"]["weights"]
        else:
            assert (
                d["model"] == out["spec"]["base"] and d["update"] == out["spec"]["eye"]
            )
            assert d["eqr_sha256"] == key and d["text"] == item["text"]
            assert d["original"]["sha256"] == pair.original.fingerprint
            assert d["proposed"]["sha256"] == pair.reading.fingerprint
        if tag.startswith("reopen_"):
            original = items[tag[7:]]
            assert original["packet"] == key and original["text"] == item["text"]
            stats["reopen"] += 1
        if tag in ("en", "zh", "writing") or tag[:-1] in s.PATHS:
            assert "reopen_" + tag in items
    for lang in ("en", "zh"):
        for tag, key in [
            (lang, row[lang]["page"]),
            *((f"q_{lang}{i}", key) for i, key in enumerate(row[lang]["questions"])),
        ]:
            result = items[tag]
            if result["packet"]:
                raw = images.read(key + ".png")
                assert c.digest(raw) == key
                crop(raw, result, pairs[result["packet"]], stats)
    writing(items["en"], items["writing"], pairs, ink, stats)
    for j in ("0", "1"):
        q = items["q_zh" + j]
        answer(items["writing"], q, items["page" + j], pairs, stats, items["en"])
        answer(items["zh"], q, items["published" + j], pairs, stats)
        for k, a0 in (("quote", q), ("english", items["q_en" + j])):
            selected = items[k + "_selection" + j]
            answer(items["en"], a0, selected, pairs, stats)
            writing(selected, items[k + j], pairs, ink, stats)
        grand.add((row["group"], j))


def main(pin):
    t, b = s.begin(
        "verification",
        c.check(s.path("outputs"), pin),
        s.R / "verify.py",
        *emit.BIND,
        "equisymbol/ink_translation/addresses.py",
    )
    out = s.read("outputs", pin)
    data = s.read("reservation", out["reservation"])
    grand, seen, stats = set(), set(), Counter()
    ink = a.Surface(fi.inventory()["grid"])
    with ZipFile(s.file(out, emit.INK)) as z, ZipFile(s.file(data, r.IMAGES)) as images:
        for row, rec in zip(
            s.rows(data, r.SOURCES), s.rows(out, emit.OUTPUT), strict=True
        ):
            visit(row, rec, grand, images, z, seen, stats, out, ink)
        assert sorted(z.namelist()) == sorted(x + ".eqr" for x in seen)
    assert len(grand) == data["questions"] and len(seen) == out["unique"]
    assert stats["reopen"] == out["counts"]["reopened"]
    print(stats, flush=True)
    s.finish(
        "verification",
        t,
        b,
        outputs=pin,
        reservation=out["reservation"],
        stats=stats,
        questions=len(grand),
        unique=len(seen),
        reentry=stats["reopen"] > 0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
