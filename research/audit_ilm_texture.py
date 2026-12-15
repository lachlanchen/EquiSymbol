"""Independent score and native-pixel verification before the new label join."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
import fitz
import numpy as np
from numcodecs import blosc

from research import audit_ilm_pairs as verify, emit_ilm_texture as emit
from research.ilm_biography_data import sha, read, write, check, unpack
from radial.stream_folio import Folio, Glyph
from radial.ilm import ink, texture

pages = emit.course
images = emit.images
FINAL = images.HOME / "verified.json"


def outputs(answer, photo, boxes, lines, counts):
    expected = {
        p for row in answer["answers"].values() for z in row.values() for p in z["positions"] if p >= 0
    }
    check(set(map(int, answer["cells"])) == expected, "no missing glyph carriers")
    for p in expected:
        j, m = divmod(p, 32)
        record = answer["cells"][str(p)]
        check(m + 1 == record["length"] and lines[j] == lines[j + m], "stop and address")
        items = []
        for token in record["frames"]:
            raw = (emit.HERE / "pixels" / (token + ".png")).read_bytes()
            check(sha256(raw).hexdigest() == token, "frame")
            items.append(raw)
        pred = Folio.join(items)
        want = Folio(
            tuple(Glyph.from_image(photo.crop(tuple(r))) for r in boxes[j : j + m + 1].tolist())
        )
        check(pred == want and pred.fingerprint == record["visual"], "lossless pictures")
        counts["original_ink"] += len(want)
        counts["intervals"] += 1


def audit(split, method, source, row, prev, answers, doc, counts, error):
    n = source["page"]
    check(prev["page"] == answers["page"] == row["page"] == n, "page")
    check(sha(pages.file(n)) == source["file"] == row["initial"], "original source")
    check(source["photo"] == row["image"], "full photo")
    number = len(source["queries"])
    counts.update(pages=1, requests=number)
    if not row["changed"]:
        check(
            not row["asset"] and row["n"] == source["n"] and row["source"] == source["source"], "reuse"
        )
    if "prior" in answers:
        check(
            not row["changed"]
            and not row.get("control")
            and answers == dict(page=n, prior=pages.code(prev)),
            "original questions and all fields",
        )
        counts["reused"] += number
        return
    if row.get("control"):
        check(prev["scores"][method] == answers["scores"], "identical control tensor")
        for name, d in emit.control_delta(emit.original(prev, method), answers["answers"]).items():
            error["control_" + name] = max(error["control_" + name], d)
        counts["control"] += 1
    else:
        check(row["changed"], "recomputed")
    photo = pages.optics.original(doc[n - 1]).convert("RGBA")
    x, boxes, lines = images.retrieve(split, row, source)
    fresh = texture.DenseInput(press="trained").stream(photo)
    rendered, marks = ink.ribbon(fresh)
    check(
        sha256(photo.tobytes()).hexdigest() == source["photo"]
        and fresh.visual.fingerprint == row["source"]
        and np.array_equal(pages.learn.boxes(fresh), boxes)
        and np.array_equal(x, rendered)
        and np.array_equal(lines, marks),
        "public sensor",
    )
    rows = answers["answers"]
    want = list(dict.fromkeys(q["query"] for q in source["queries"]))
    check(list(rows) == want, "every prompt")
    file = emit.scores(n)
    check(sha(file) == answers["scores"], "response tensor")
    starts, mask = verify.partition(lines)
    j = 0
    with file.open("rb") as border:
        while j < len(want):
            width = min(len(want) - j, 8, max(1, 32768 // len(boxes)))
            block = emit.base.get_array(border, (width, 2, len(mask)))
            counts["scores"] += int(block.size)
            for potentials in block:
                check(tuple(rows[want[j]]) == ("independent", "grouped"), "both rules")
                verify.best(potentials, starts, lines, mask, rows[want[j]], counts, error)
                j += 1
        check(not border.read(1), "all raw values")
    outputs(answers, photo, boxes, lines, counts)
    counts.update(physical=len(want), logical=number)


def inputs(split, cfg):
    return zip(
        pages.load(cfg["streams"], split)[1],
        unpack(images.paths(split)),
        unpack(emit.base.path(split)),
        unpack(emit.path(split)),
        strict=True,
    )


def run(pin):
    t = pages.optics.begin()
    check(not FINAL.exists(), "new trial")
    blosc.set_nthreads(1)
    archive = emit.verified(pin)
    cfg = images.sealed(archive["config"]["pages"])
    counts = {}
    errors = Counter()
    with fitz.open(pages.source.BOOK) as doc:
        for s in images.TEST:
            z = counts[s] = Counter()
            for i, (r, c, p, a) in enumerate(inputs(s, cfg), 1):
                audit(s, archive["config"]["fit"], r, c, p, a, doc, z, errors)
                if not i % 40:
                    print(s, i, z["physical"], flush=True)
            compare = archive["splits"][s]["counts"]
            check(
                all(
                    z[k] == compare[k]
                    for k in ("requests", "pages", "logical", "reused", "control", "scores", "physical")
                )
                and z["intervals"] == compare["unique_intervals"]
                and z["solutions"] == z["physical"] * 2,
                "coverage",
            )
    check(archive == emit.verified(pin), "unchanged")
    report = dict(
        freeze=pin,
        counts=counts,
        code=sha(Path(__file__)),
        reducer=sha(Path(verify.__file__)),
        errors=errors,
        cost=pages.optics.cost(t),
    )
    write(FINAL, report)
    print(sha(FINAL), report["cost"])


def verified(pin, proof):
    check(proof and sha(FINAL) == proof, "proof")
    z = read(FINAL)
    check(
        z["freeze"] == pin
        and z["code"] == sha(Path(__file__))
        and z["reducer"] == sha(Path(verify.__file__)),
        "closure",
    )
    return emit.verified(pin)


if __name__ == "__main__":
    run(*sys.argv[1:])
