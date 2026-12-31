"""Build natural-question and location records independently of any answers from a reader."""

from pathlib import Path
import json
import unicodedata
from .nhc import PUBLIC, ROOT, checked, dump, sha
from .browser import pictured

DOCUMENTS = "f37cc924351c8507d7a91d96f80f2c6a85614b6febbfaa63176182c005a317cf"
VIEWS = ("page", "both", "other", "type")


def clean(s):
    return (
        " ".join(unicodedata.normalize("NFKC", s).casefold().split())
        .strip()
        .strip(".!?。？！")
        .strip()
    )


def marks(cells, answer):
    offsets = []
    text = []
    for i, (v, box) in enumerate(cells):
        for w in unicodedata.normalize("NFKC", v).casefold():
            if w.isspace():
                if text and text[-1] != " ":
                    text.append(" ")
                    offsets.append(i)
            else:
                text.append(w)
                offsets.append(i)
    txt = "".join(text)
    phrase = clean(answer)
    if not phrase or txt.count(phrase) != 1:
        raise ValueError("Expected one precise reference address")
    j = txt.index(phrase)
    start = offsets[j]
    end = offsets[j + len(phrase) - 1] + 1
    boxes = [b for z, b in cells[start:end] if b and z.strip()]
    assert boxes and all(x1 < x2 and y1 < y2 for x1, y1, x2, y2 in boxes)
    assert clean("".join(x[0] for x in cells[start:end])) == phrase
    return dict(text=answer, start=start, stop=end, boxes=boxes)


def sources():
    return json.loads(checked(PUBLIC / "documents.json", DOCUMENTS))["documents"]


def key_record(cases, inventories):
    if len(inventories) != 13:
        raise ValueError("The whole season is required")
    issued = []
    references = []
    queries = {}
    for report, qa in zip(inventories, cases, strict=True):
        i = report["i"]
        page = json.loads(checked(ROOT / f"{i}.json", report["material"]))
        assert len(qa) == 2
        local = []
        for slot, (question, a) in enumerate(qa, 1):
            uid = f"{i:02d}-{slot}"
            if clean(page["text"]).count(clean(a)) != 1:
                raise ValueError("Ambiguous extracted text for " + uid)
            try:
                loc = marks(page["cells"], a)
            except ValueError as e:
                raise ValueError("Ambiguous source address for " + uid) from e
            assert len(a) <= 96 and len(question) <= 256
            assert all(
                0 <= x < X <= report["dimensions"][0]
                and 0 <= y < Y <= report["dimensions"][1]
                for x, y, X, Y in loc["boxes"]
            )
            assert all(
                loc["start"] >= other["stop"] or loc["stop"] <= other["start"]
                for other in local
            )
            local.append(loc)
            raw = pictured(question)
            pin = sha(raw)
            queries[pin] = raw
            issued.append(
                dict(
                    id=uid,
                    report=i,
                    question=question,
                    ink=pin,
                    page=report["image"],
                    other=inventories[i % 13]["image"],
                    start=loc["start"],
                    end=loc["stop"],
                    address=sha(json.dumps(loc, sort_keys=True).encode()),
                )
            )
            references.append(dict(id=uid, **loc))
    assert len(queries) == len(issued) == 26
    return issued, references, queries


def seal():
    assert __debug__ and not (PUBLIC / "questions.json").exists()
    issued, reference, questions = key_record(
        json.loads((ROOT / "proposed.json").read_bytes()), sources()
    )
    signed = dump(ROOT / "keys.json", reference)
    for key, image in questions.items():
        (ROOT / (key + ".png")).write_bytes(image)
    public = dict(
        documents=DOCUMENTS,
        reference=signed,
        views=list(VIEWS),
        questions=issued,
        program=sha(Path(__file__)),
        font=sha(Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")),
        typesetter=sha(Path("research/visual_desk/browser.py")),
    )
    print(len(issued), dump(PUBLIC / "questions.json", public))


if __name__ == "__main__":
    seal()
