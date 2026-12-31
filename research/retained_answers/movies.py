"""Restore Page and the constrained reader on unseen pictures. Seal before grading."""

from collections import Counter
from functools import lru_cache
from zipfile import ZipFile
import sys
import torch

from equisymbol.responsive_page import Reader
from research.answer_address import emit, seal
from . import study as s, survey
from research.paired_refusal import project
from .study import c, orig

OUT = "responses.gz"
PIXELS = "packets.zip"
INK = survey.F + "pictures.zip"
SIDES = ("first", "second")
ARMS = ("page", "paired")
ORIGINAL = "unconstrained"


def run(sources, previous, fixed, archive):
    ids = sources["files"]
    assert INK in ids
    cal = orig.read("calibration", s.CAL)
    engines = [
        Reader.load(orig.file(cal, "page.json"), pin=cal["files"]["page.json"]),
        Reader.load(s.file(fixed, "reader.json"), pin=fixed["files"]["reader.json"]),
    ]
    assert engines[1].cuts == tuple(fixed["cuts"])
    boxes = emit.Recorder(archive)
    front = engines[0]

    @lru_cache(maxsize=2)
    def paper(p):
        return front.open(p)

    @lru_cache(maxsize=1)
    def question(q):
        return front.question(q)[0]

    with ZipFile(s.file(sources, INK)) as photos:

        def load(k):
            if not k:
                return None
            image = photos.read(k)
            assert c.digest(image) == k
            return image

        for r in s.rows(sources, survey.IDS):
            for mode in ("typed", "pictured"):
                prompt = load(r["request"]) if mode == "pictured" else r["prompt"]
                for i, side in enumerate(SIDES):
                    a = load(r["pictures"][i]) if mode == "pictured" else r["plots"][i]
                    entry = dict(
                        id=r["id"],
                        movie=r["movie"],
                        side=side,
                        mode=mode,
                        source=None if a is None else c.digest(a),
                        question=None if prompt is None else c.digest(prompt),
                    )
                    if a is None or prompt is None:
                        yield dict(entry, error="typeface")
                        continue
                    try:
                        p = paper(a)
                        q = question(prompt)
                        v = p.observe(q)
                    except (ValueError, KeyError, UnicodeError) as err:
                        yield dict(
                            entry,
                            error="image" if mode == "pictured" else "unreadable",
                            reason=str(err)[:120],
                        )
                        continue
                    f = front.fields(v)
                    replies = {}
                    for arm, net in zip(ARMS, engines, strict=True):
                        result = net.inspect(v, f)
                        replies[arm] = boxes.record(
                            result.decision, result.conditional, result.answer
                        )
                    assert replies["paired"] == project.update(
                        replies["page"], fixed["cuts"]
                    )
                    replies[ORIGINAL] = project.update(
                        replies["page"], previous["cuts"]
                    )
                    yield dict(
                        entry,
                        parts=replies,
                        points=boxes.mark(f[0]),
                        length=p.n,
                        prompt_length=len(q),
                    )


def confirm(sources, fixed, hashes, previous):
    totals = Counter()
    cal = orig.read("calibration", fixed["calibration"])
    old = c.read(orig.file(cal, "page.json"))
    rows = list(c.consume(s.W / OUT, hashes[OUT]))
    assert len(rows) == sources["questions"] * 4
    with ZipFile(c.check(s.W / PIXELS, hashes[PIXELS])) as z:
        assert z.testzip() is None
        media = seal.old.Pictures(z)
        for j, r in enumerate(s.rows(sources, survey.IDS)):
            for k, (mode, side) in enumerate(
                (m, v) for m in ("typed", "pictured") for v in SIDES
            ):
                a = rows[4 * j + k]
                assert (a["movie"], a["id"], a["mode"], a["side"]) == (
                    r["movie"],
                    r["id"],
                    mode,
                    side,
                )
                i = SIDES.index(side)
                inp = r["plots"][i] if mode == "typed" else None
                assert a["source"] == (
                    c.digest(inp) if mode == "typed" else r["pictures"][i]
                )
                assert a["question"] == (
                    c.digest(r["prompt"]) if mode == "typed" else r["request"]
                )
                if "error" in a:
                    assert "parts" not in a
                    totals[mode + "_" + a["error"]] += 1
                    continue
                for method, cuts in zip(
                    (*ARMS, ORIGINAL),
                    (old["cuts"], fixed["cuts"], previous["cuts"]),
                    strict=True,
                ):
                    action = seal.check(a["parts"][method], a, media, cuts, inp)
                    totals[mode + "_" + method + "_" + action] += 1
    return totals


@torch.inference_mode()
def main(pin, fit, control):
    t, b = s.begin(
        "responses",
        s.R / "movies.py",
        s.first.R / "project.py",
        s.R / "survey.py",
        orig.R / "emit.py",
        orig.R / "seal.py",
        orig.calc.R / "emit.py",
        orig.calc.R / "seal.py",
        s.E / "mark_sheet.py",
        s.E / "turn_reader.py",
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    sources = s.read("survey", pin)
    assert sources["questions"] > 0 and sources["fit"] == fit
    previous = s.first.read("fit", s.FIRST_FIT)
    fixed = s.read("fit", fit)
    verify = s.read("verification", control)
    assert s.read("result", verify["result"])["fit"] == fit and verify["verified"]
    with ZipFile(s.W / PIXELS, "x") as z:
        records = c.rows(s.W / OUT, run(sources, previous, fixed, z))
    files = {OUT: records, PIXELS: c.sha(s.W / PIXELS)}
    actions = confirm(sources, fixed, files, previous)
    print(actions, flush=True)
    s.finish(
        "responses",
        t,
        b,
        verified=True,
        previous=s.FIRST_FIT,
        fit=fit,
        survey=pin,
        control=control,
        files=files,
        actions=actions,
        records=4 * sources["questions"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
