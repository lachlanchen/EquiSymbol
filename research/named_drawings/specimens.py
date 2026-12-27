"""Select the diagnosed mistake and the first paired gain and failure per language."""

from io import BytesIO
import sys

from PIL import Image
from equisymbol.visual_dialogue import print_run, reading
from radial.stream_folio import png

from . import study as s, write as w
from .study import c

PREVIOUS = c.BASE / "page-budget"
PUBLIC = s.A / "examples"


def pair(tag, raw, credit):
    pictures = reading.opaque(raw)
    page, boxes = print_run.proof(pictures)
    assert print_run.recover(page, boxes) == pictures
    # The public figure is opaque. Check every colour sample again after the conversion.
    assert page.getchannel("A").getextrema() == (255, 255)
    display = png(page.convert("RGB"))
    assert (
        print_run.recover(Image.open(BytesIO(display)).convert("RGBA"), boxes)
        == pictures
    )
    provenance = []
    for cell in pictures.cells:
        (row,) = [r for r in credit if r["digest"] == cell.digest]
        assert all(
            a["license"] in ("Public domain", "CC0 1.0", "CC0")
            for a in row["addresses"]
        )
        provenance.append(row)
    return dict(
        packet=c.install(PUBLIC / (tag + ".eqg"), lambda f: f.write(raw)),
        png=c.install(PUBLIC / (tag + ".png"), lambda f: f.write(display)),
        drawings=provenance,
        boxes=boxes,
        stem=tag,
    )


def main(pin):
    t, b = s.begin(
        "specimens",
        s.R / "specimens.py",
        s.path("audit"),
        s.A / "hits.jsonl.gz",
        PREVIOUS / "edition.json",
        PREVIOUS / "examples/illustration/source.json",
    )
    a = s.read("audit", pin)
    d = s.read("result", a["result"])
    release = s.read("answers", d["answers"])
    entries = list(c.consume(s.A / "hits.jsonl.gz", d["hits"]))
    qs = c.read(s.path("reservation"))["queries"]
    source = PREVIOUS / "examples/illustration"
    previous = c.read(PREVIOUS / "edition.json")["files"]["illustration/drawings.eqg"]
    old = pair(
        "horse-general",
        c.check(source / "drawings.eqg", previous).read_bytes(),
        c.read(source / "source.json")["page"],
    )
    new = c.read(w.OUTPUT / "horse/reply.json", release["horse"])
    examples = {"general": old}
    if new["complete"]:
        examples["named"] = pair(
            "horse-named",
            c.check(
                w.OUTPUT / "horse/answer.eqg", new["files"]["answer.eqg"]
            ).read_bytes(),
            new["sheet"]["entries"],
        )
        assert [r["digest"] for r in examples["named"]["drawings"]] == d["example"][
            "received"
        ]
    bank = s.atlas.Atlas()
    cases = {}
    for lang in ("en", "zh"):
        selected = [
            (u, v) for u, v in zip(entries[::2], entries[1::2]) if u["language"] == lang
        ]
        for category in ("gain", "failure"):
            for family in selected:
                correct = all(row["hits"]["named"] for row in family)
                old_correct = all(row["hits"]["general"] for row in family)
                if not (
                    (category == "gain" and correct and not old_correct)
                    or (category == "failure" and not correct)
                ):
                    continue
                instances = []
                for row in family:
                    n = row["index"]
                    q = qs[n]
                    doc = w.OUTPUT / str(n)
                    r = c.read(doc / "general/reply.json")
                    tag = f"{lang}-{category}-{n}"
                    example = dict(
                        query=q["question"],
                        index=n,
                        input=c.install(
                            PUBLIC / (tag + "-question.png"),
                            lambda f: f.write(
                                c.check(
                                    s.BANK / f"{n}-normal.png", q["files"]["normal"]
                                ).read_bytes()
                            ),
                        ),
                        label=row["heading"],
                        read=row["heading_read"],
                        request=q["fields"],
                        expected=row["expected"],
                        general=row["actions"]["general"],
                        named=row["actions"]["named"],
                        closed=row["closed"],
                        status=row["named_stop"],
                        source=s.table(bank, row["heading"]).records(),
                    )
                    if row["actions"]["named"]:
                        record = pair(
                            tag,
                            (doc / "named/answer.eqg").read_bytes(),
                            r["sheet"]["entries"],
                        )
                        assert [v["digest"] for v in record["drawings"]] == row[
                            "actions"
                        ]["named"]
                        example["issued"] = record
                    instances.append(example)
                cases[lang + "_" + category] = instances
                break
    s.publish("specimens", t, b, audit=pin, horse=examples, examples=cases)


if __name__ == "__main__":
    main(*sys.argv[1:])
