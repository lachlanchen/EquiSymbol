"""Read every delivered glyph back, including responses that did not stop."""

from collections import Counter
import json
from io import BytesIO
from math import isclose
import sys
from zipfile import ZipFile

from PIL import Image
from equisymbol.document_eye import conversation, pages
from equisymbol.visual_dialogue import reading
from . import study as s, questions as q, emit
from .study import c

ROWS = "answers.jsonl.gz"

FILES = (
    s.R / "seal.py",
    s.R / "questions.py",
    s.R / "emit.py",
    s.path("responses"),
    s.path("questions"),
    *c.BASE_SOURCE,
)


def verify_arm(z, call, r, facts, img):
    mode = call["arm"]
    raw = mode in ("symbols", "vision")
    base = dict(
        group=r["group"],
        ordinal=r["ordinal"],
        lang=r["lang"],
        arm=mode,
        failed=call["failed"],
        seconds=call["seconds"],
        parity="parity" in call,
    )
    if call["failed"]:
        return dict(
            base,
            route="unavailable",
            stop="error",
            valid=False,
            planes=[],
            text=None,
            suggestion=None,
            chars=0,
            steps=0,
            positions=0,
        )
    rec = call["record"]
    assert rec["format"] == "EquiSymbol/Question/1" and rec["limit"] == s.LIMIT
    assert rec["projection"] == (mode in ("combined", "symbols"))
    names = rec["sha256"]
    if base["parity"]:
        assert r["group"] == 0 and mode in ("vision", "photograph")
        assert c.digest(json.dumps(rec["answer"], sort_keys=True)) == call["parity"]
    elif r["group"] == 0:
        assert mode in ("symbols", "combined")
    data = {k: z.read(d) for k, d in names.items()}
    steps = conversation.replay(rec, {k: data[k] for k in conversation.CORE})
    a = rec["answer"]
    assert a["stop"] in ("stop", "close", "cap") and (
        a["stop"] != "cap" or steps == s.LIMIT
    )
    assert a["valid"] == (a["text"] is not None and a["stop"] != "cap")
    eye = rec["question"]
    with Image.open(BytesIO(data["question.png"])) as got:
        assert pages.identity(got) == eye["rgb"] and list(got.size) == eye["size"]
        if raw:
            assert eye["kind"] == "strip"
            assert reading.opaque(data["question.eqg"]) == reading.spelled(
                r["question"]
            )
            assert (
                eye["fingerprint"] == facts["glyphs"]
                and names["question.eqg"] == facts["packet"]
            )
        else:
            assert eye["kind"] == "positioned" and img
            with Image.open(BytesIO(img)) as original:
                assert pages.identity(original.convert("RGB")) == pages.identity(
                    got.convert("RGB")
                )
    pkg = rec["proposal"]
    suggestion = None
    route = rec["route"]
    assert 0 < rec["positions"] <= 3072
    if route == "symbols":
        assert mode == "symbols" and pkg is None and not rec["planes"]
    else:
        (plane,) = rec["planes"]
        assert len(plane["fingerprint"]) == 64 and 0 < plane["length"] <= 2560
        if route == "combined":
            assert mode == "combined" and pkg is not None
            strip = reading.opaque(data["proposal.eqg"])
            suggestion = pkg["text"]
            assert 0 < len(strip) <= 256 and reading.spelled(suggestion) == strip
            assert strip.fingerprint == pkg["fingerprint"]
            assert conversation.source_files(reading.channel(strip), "proposal") == {
                k: v for k, v in data.items() if k.startswith("proposal.")
            }
        else:
            assert route == "vision" and pkg is None
    return dict(
        base,
        route=route,
        stop=a["stop"],
        valid=a["valid"],
        planes=rec["planes"],
        text=a["text"],
        suggestion=suggestion,
        chars=a["size"],
        steps=steps,
        positions=rec["positions"],
        sha256=names,
        question=eye,
        answer=a["visible"],
    )


def main(pin):
    now, b = s.begin("seal", *FILES)
    run = s.read("responses", pin)
    rows, assets = q.read(run["source"], reproduce=True)
    ledger = []
    projections = Counter()
    parity = 0
    same_grid = 0
    seconds = Counter()
    with ZipFile(assets) as faces:
        for i in range(s.SIZE):
            req = rows[3 * i : 3 * i + 3]
            with ZipFile(s.file(run, emit.name(i))) as pack:
                group = emit.index(pack, run["bindings"], req)
                for key in pack.namelist():
                    if key != "index.json":
                        assert c.digest(pack.read(key)) == key
                for d, r in zip(group["calls"], req, strict=True):
                    facts = d["digital"]
                    projections[facts["ids"]] += 1
                    photo = faces.read(r["photo"]) if r["photo"] else None
                    quartet = {}
                    for call in d["observations"]:
                        a = verify_arm(pack, call, r, facts, photo)
                        quartet[a["arm"]] = a
                        ledger.append(a)
                        parity += int(a["parity"])
                        seconds[a["arm"]] += a["seconds"]
                    assert set(quartet) == set(s.ARMS)
                    for k, h in (("vision", "symbols"), ("photograph", "combined")):
                        x, y = quartet[k], quartet[h]
                        if not x["failed"] and not y["failed"]:
                            assert x["question"] == y["question"]
                            if h == "combined":
                                assert x["planes"] == y["planes"]
                                same_grid += 1
                            if y["route"] == "vision":
                                assert (
                                    x["planes"] == y["planes"]
                                    and x["sha256"] == y["sha256"]
                                )
    assert (
        len(ledger) == run["attempts"]
        and Counter(a["route"] for a in ledger) == run["roles"]
    )
    for k, v in seconds.items():
        assert isclose(v, run["summed_s"][k], abs_tol=1e-8)
    files = {ROWS: c.rows(s.W / ROWS, ledger)}
    assert list(s.rows(dict(files=files), ROWS)) == ledger
    s.finish(
        "seal",
        now,
        b,
        responses=pin,
        files=files,
        source=run["source"],
        calls=len(ledger),
        exact_image_tensors=same_grid,
        matched_conversation=parity,
        token_checks=dict(projections),
        decisions=sum(a["steps"] for a in ledger),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
