"""Publish unaltered visible questions, issued packets and attributed pages."""

import sys
from radial.stream_folio import png
from equisymbol.visual_dialogue import ink, reading
from . import study as s
from .study import c

PUBLIC = s.A / "examples"


def chosen(rows, lang):
    """Give the first gain, miss and request for an unavailable form in family order."""
    view = [r for r in rows if r["side"] == "standard" and r["lang"] == lang]
    assert len(view) % 3 == 0
    result = {}
    for a, b, z in zip(view[::3], view[1::3], view[2::3], strict=True):
        assert a["family"] == b["family"] == z["family"]
        assert [a["direction"], b["direction"], z["direction"]] == [
            "first",
            "second",
            "absent",
        ]
        new, old = (
            all(r["predictions"][arm]["hit"] for r in (a, b))
            for arm in ("compact", "original")
        )
        if new and not old:
            result.setdefault("gain", [a, b])
        if not new:
            result.setdefault("miss", [a, b])
        result.setdefault("absent", [z])
        if z["predictions"]["compact"]["cells"]:
            result.setdefault("false_return", [z])
    return result


def install(folder, name, raw):
    dest = folder / name
    if dest.exists():
        assert dest.read_bytes() == raw
        return c.sha(dest)
    return c.install(dest, lambda f: f.write(raw))


def copy(arm, tag, issuer, out):
    path = s.W / arm / tag
    reply = c.read(path / "reply.json", issuer)
    for f, h in reply["files"].items():
        c.check(path / f, h)
    captured = {}
    for f in ("question.png", "answer.eqg", "answer.png", "reference.png", "title.png"):
        if f in reply["files"]:
            captured[f] = install(out, f, (path / f).read_bytes())
            assert captured[f] == reply["files"][f]
    entries = (reply.get("sheet") or {}).get("entries", [])
    for row in entries:
        assert row["addresses"] and all(
            x["license"] in ("CC0", "CC0 1.0", "Public domain")
            for x in row["addresses"]
        )
    cells = []
    if "answer.eqg" in captured:
        cells = [
            g.digest for g in reading.opaque((out / "answer.eqg").read_bytes()).cells
        ]
        assert all(sum(e["digest"] == d for e in entries) == 1 for d in cells)
        assert cells == reply["answer"]["cells"]
    assert bool(cells) == reply["complete"]
    return dict(
        files=captured,
        credit=entries,
        heading=(reply.get("sheet") or {}).get("title"),
        cells=cells,
        status=reply["status"],
        stop=reply["stop"],
        issuer=issuer,
        focus=reply.get("focus"),
        answer=reply["answer"],
    )


def main(pin):
    t, b = s.begin(
        "examples", s.R / "examples.py", s.path("audit"), s.A / "outcomes.jsonl.gz"
    )
    a = s.read("audit", pin)
    assert a["verified"]
    result = s.read("result", a["result"])
    sealed = s.read("sealed", result["sealed"])
    plan = s.read("reservation", sealed["reservation"])
    rows = list(c.consume(s.A / "outcomes.jsonl.gz", result["ledger"]))
    cases = {}
    labels = {}
    for lang in ("en", "zh"):
        for kind, group in chosen(rows, lang).items():
            labels[f"{lang}-{kind}"] = [r["index"] for r in group]
            for row in group:
                i = row["index"]
                q = plan["cases"][i]
                if str(i) in cases:
                    continue
                tag = f"{i}-standard"
                dst = PUBLIC / tag
                original = c.check(s.BANK / (tag + ".png"), row["source"]).read_bytes()
                assert row["source"] == q["files"]["standard"]
                picture = install(dst, "source.png", original)
                examples = {}
                for arm in ("original", "compact"):
                    x = row["predictions"][arm]
                    y = copy(arm, tag, x["issuer"], dst / arm)
                    assert y["cells"] == x["cells"] and y["heading"] == x["head"]
                    assert y["files"].get("answer.eqg") == x["packet"]
                    assert ink.visual_hash(ink.photo(original)) == ink.visual_hash(
                        ink.photo((dst / arm / "question.png").read_bytes())
                    )
                    examples[arm] = dict(**y, hit=x["hit"])
                cases[str(i)] = dict(
                    query=q["text"],
                    title=row["head"],
                    fields=q["fields"],
                    box=q["box"],
                    source=picture,
                    expected=row["expected"],
                    directory=tag,
                    arms=examples,
                )
    horse = {}
    for arm, h in sealed["pins"].items():
        read = s.read(arm, h)
        horse[arm] = copy(
            arm, "horse", read["example"]["reply"], PUBLIC / "horse" / arm
        )
        assert horse[arm]["cells"] == sealed["arms"][arm]["example"]["cells"]
    truth = s.prior.table(s.atlas.Atlas(), "馬")
    ref = png(truth.render()[0])
    if horse["compact"]["heading"] == "馬":
        assert ref == (PUBLIC / "horse" / "compact" / "reference.png").read_bytes()
    s.publish("examples", t, b, audit=pin, chosen=labels, cases=cases, horse=horse)


if __name__ == "__main__":
    main(*sys.argv[1:])
