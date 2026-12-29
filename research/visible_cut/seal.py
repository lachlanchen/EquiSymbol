"""Replay every output raster and verify visible identity before reading references."""

from collections import Counter
import sys
from zipfile import ZipFile
from research.press_test import cmrc, seal as old
from equisymbol.visual_dialogue import print_run
from equisymbol.reading_on import lens
from equisymbol import leaf
from radial.stream_folio import Folio, png
from .study import P, R, s, c, FORMS, DIRECT, read, start, reopen, file, finish


def inspect(files, record, source, item, q, form):
    if not record["complete"]:
        assert record["stop"] == "reject" and not files
        return
    assert record["stop"] == "interval"
    assert set(files) == {
        "answer.png",
        "answer.eqg",
        "source.png",
        "source.eqg",
        "question.png",
        "question.eqg",
        "excerpt.png",
        "source-marked.png",
    }
    tapes = {}
    for name in ("source", "question", "answer"):
        boxes = (
            record["positions"] if name == "answer" else record["fields"][name]["boxes"]
        )
        tapes[name] = old.stream(files[name + ".eqg"]).ink
        assert tapes[name] == print_run.recover(
            old.open_image(files[name + ".png"]), boxes
        )
    assert tapes["question"].cells == tuple(lens.paint(x) for x in q["q"])
    raw = old.open_image(files["source.png"])
    if form in DIRECT:
        assert tapes["source"].cells == tuple(lens.paint(x) for x in item["passage"])
    else:
        img = s.payload(source, item, form).convert("RGBA")
        assert img.size == raw.size and img.tobytes() == raw.convert("RGBA").tobytes()
    i, j = record["location"]["answer"]
    a, b = record["location"]["quotation"]
    assert 0 <= a <= i < j <= b <= record["marks"] == len(tapes["source"])
    assert 0 < j - i == record["length"] <= 128
    assert record["boxes"] == record["fields"]["source"]["boxes"][i:j]
    assert tapes["source"].cells[i:j] == tapes["answer"].cells
    if form in ("typed", "ids"):
        assert record["copy"] == item["passage"][i:j]
    else:
        assert record["copy"] is None
    assert files["source-marked.png"] == png(leaf.marked(raw, record["boxes"]))
    crop, positions = print_run.proof(Folio(tapes["source"].cells[a:b]))
    assert files["excerpt.png"] == png(leaf.marked(crop, positions[i - a : j - a]))


def main(pin):
    t, b = start("seal", R / "seal.py", s.R / "seal.py", file("write"))
    issued = read("write", pin)
    original, docs = s.inputs(issued["reservation"])
    records = iter(reopen(issued))
    modes = Counter()
    first = None
    exact = 0
    seen = set()
    with ZipFile(
        c.check(P / "outputs.zip", issued["files"]["outputs.zip"])
    ) as outputs, s.archive(original, "media.zip") as source:
        for i, item in enumerate(docs, 1):
            for q in item["questions"]:
                signatures = []
                for form in FORMS:
                    r = next(records)
                    assert (r["id"], r["question"], r["form"]) == (
                        item["id"],
                        q["id"],
                        form,
                    )
                    record = r["record"]
                    files = {k: s.take(outputs, h) for k, h in record["sha256"].items()}
                    seen.update(record["sha256"].values())
                    inspect(files, record, source, item, q, form)
                    modes[form] += int(record["complete"])
                    if form in DIRECT:
                        signatures.append(
                            [record["sha256"], record.get("location", {}).get("answer")]
                        )
                if all(sig == signatures[0] for sig in signatures) and signatures[0][0]:
                    exact += 1
                elif first is None:
                    first = (i, q["id"])
            if i % 8 == 0:
                print(i, exact, flush=True)
        assert next(records, None) is None
        assert len(outputs.namelist()) == len(seen) and set(outputs.namelist()) == seen
    finish(
        "seal",
        t,
        b,
        write=pin,
        reservation=issued["reservation"],
        calls=issued["rows"],
        replayed=modes,
        tapes=exact,
        first_disagreement=first,
        verified=True,
    )


if __name__ == "__main__":
    with cmrc.edition():
        main(*sys.argv[1:])
