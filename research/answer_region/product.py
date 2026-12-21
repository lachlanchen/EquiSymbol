"""Run the ordinary region reader on preselected sources and check the returned packets."""

from hashlib import sha256
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np
from PIL import Image
from equisymbol import answer_with_region as client
from equisymbol.visual_dialogue import reading, ink
from radial.ilm.tokens import Pieces, lexicon
from research.visual_dialogue import common as c
from . import writer, source, seal, study as s, fetch

CUP = s.A / "coffee.png"
DOC = c.BASE / "sightline/article.png"
QUESTIONS = (
    "What utensil is next to the cup?",
    "What color is the inside of the cup?",
    "咖啡杯放在什么颜色的碟子上？",
    "How many Chinese drawing requests did Convolution get right?",
    "In the row Pictures first, what was the adapted cost in ms?",
)
PUBLIC = s.A / "examples"
PRIVATE = s.W / "product"


def authenticated(pin, plan):
    check = s.read("recount", pin)
    if not check["passed"]:
        raise ValueError("Recount missing")
    grade = s.read("result", check["result"])
    verified = s.read("seal", grade["seal"])
    generated = seal.archive(verified["emit"])
    args = c.check(s.A / "examples.md", plan).read_text()
    if any(q not in args for q in QUESTIONS):
        raise ValueError("Different questions")
    c.check(CUP, "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7")
    c.check(DOC, "406bacb14d965eaee2258a1466c5bc2cb05c51ebbf35016682e75d8b9a6a30be")
    return generated


def receive(path):
    value = client.Carrier.receive(lexicon(), path.read_bytes())
    if value.corrections:
        raise ValueError("Unexpected transport errors")
    return value


def check(folder, meta):
    for k, h in meta["files"].items():
        c.check(folder / k, h)
    if not c.read(folder / "reply.json") == c.orjson.loads(c.orjson.dumps(meta)):
        raise ValueError("Changed public report")
    answer = receive(folder / "answer.eqg")
    lead = receive(folder / "decisions.eqg")
    if (
        meta["answer"]["visible"] != answer.ink.fingerprint
        or lead.ink.fingerprint != meta["answer"]["raw"]
    ):
        raise ValueError("Wrong returned surface")
    info = meta["region"]
    with Image.open(folder / "page.png") as source_image:
        photo = source_image.convert("RGB")
    pixels = np.asarray(photo.convert("RGBA")).copy()
    with Image.open(folder / "mask.png") as binary:
        mask = np.asarray(binary).astype(bool)
        if (binary.getbbox() or ()) != tuple(info["box"] or ()):
            raise ValueError("Wrong output boundaries")
    pixels[~mask] = 0
    if int(mask.sum()) != info["area"] or ink.visual_hash(photo) != info["source"]:
        raise ValueError("Location mismatch")
    if info["area"]:
        rebuild = np.zeros_like(pixels)
        for tile in info["tiles"]:
            rect = receive(folder / tile["file"])
            if len(rect.ink.cells) != 1 or rect.ink.fingerprint != tile["fingerprint"]:
                raise ValueError("Bad selected rectangle")
            left, top, right, bottom = tile["box"]
            rebuild[top:bottom, left:right] = rect.ink.cells[0].pixels()
        np.testing.assert_array_equal(pixels, rebuild)
        left, top, right, bottom = info["box"]
        with Image.open(folder / "region.png") as result:
            np.testing.assert_array_equal(
                np.asarray(result), pixels[top:bottom, left:right]
            )
    elif info["tiles"] or (folder / "region.png").exists():
        raise ValueError("Empty mask was given content")
    return c.digest(mask.tobytes())


def ask(api, label, question, page, *, phrase=True, typed=False):
    start = perf_counter()
    answer = api.ask(question, page=page, typed=typed, phrase=phrase)
    elapsed = perf_counter() - start
    directory = PRIVATE / label
    doc = answer.save(directory)
    digest = check(directory, doc)
    return doc, digest, elapsed


def private(api, archive):
    receipt, _, rows = source.sources(archive["source"])
    source.edition(receipt["edition"], ["val"])
    status = []
    original = iter(seal.content(archive))
    with ZipFile(fetch.archive("val")) as photos:
        for i, row in enumerate(rows[:4]):
            raw = source.photo(photos, row)
            recovered, mask, t = ask(api, "validation" + str(i), row["question"], raw)
            saved = next(original)["views"]["intact"]
            equal = (
                c.orjson.loads(c.orjson.dumps(recovered["answer"])) == saved["record"]
            )
            status.append(
                dict(
                    answer=equal,
                    mask=mask == saved["regions"]["paired"]["pixel"],
                    elapsed=t,
                )
            )
    return status


def public(api):
    out = {}
    files = {}

    def run(k, q, page, phrase=True, typed=False):
        doc, mask, t = ask(api, k, q, page, phrase=phrase, typed=typed)
        info = doc["region"]
        keep = ["answer.png", "answer.eqg", "decisions.eqg", "question.png", "mask.png"]
        if "question/glyphs.eqg" in doc["files"]:
            keep.append("question/glyphs.eqg")
        if info["area"]:
            keep += ["region.png"] + [x["file"] for x in info["tiles"]]
        for f in keep:
            data = c.check(PRIVATE / k / f, doc["files"][f]).read_bytes()
            dest = PUBLIC / k / f
            if dest.exists():
                c.check(dest, sha256(data).hexdigest())
            else:
                c.install(dest, lambda file: file.write(data))
            dest.chmod(0o644)
            files[str(dest)] = c.sha(dest)
        out[k] = dict(
            path=doc["path"],
            answer=doc["answer"],
            region=info,
            mask=mask,
            wall_s=t,
            positions=doc["prompt_positions"],
            question_sha=doc["files"]["question.png"],
        )

    cup = CUP.read_bytes()
    for j, q in enumerate(QUESTIONS):
        run(str(j + 1), q, cup if j < 3 else DOC.read_bytes())
    path = PUBLIC / "1"
    run(
        "glyphs",
        reading.opaque((path / "question/glyphs.eqg").read_bytes()),
        cup,
        False,
    )
    run("image", (path / "question.png").read_bytes(), cup, False)
    run("typed", QUESTIONS[0], cup, typed=True)
    ids = api.reader.proc.tokenizer.encode(QUESTIONS[0], add_special_tokens=False)
    run("tokens", Pieces.partner(ids), cup)
    if out["1"]["region"]["area"]:
        run(
            "again",
            "What do you see?",
            reading.opaque((path / "region.eqg").read_bytes()),
        )
    return out, files


def main(pin, plan):
    start = s.start("product", gpu=True)
    outputs = authenticated(pin, plan)
    bound = s.bind(
        "product",
        s.path("recount"),
        s.path("fit"),
        s.WEIGHT,
        s.A / "examples.md",
        CUP,
        DOC,
        s.R / "source.py",
        s.R / "seal.py",
        s.R / "writer.py",
        *s.NET,
        "equisymbol/answer_with_region.py",
    )
    meta = {}
    with writer.opened(meta, outputs["ink"]) as reader:
        api = client.Point(reader)
        verified = private(api, outputs)
        shown, files = public(api)
    c.verify(files)
    same = {}
    for k in ("glyphs", "image", "tokens", "typed"):
        same[k] = dict(
            inputs=shown[k]["question_sha"] == shown["1"]["question_sha"],
            answer=shown[k]["answer"] == shown["1"]["answer"],
            mask=shown[k]["mask"] == shown["1"]["mask"],
        )
    s.release(
        "product",
        start,
        bound,
        recount=pin,
        gpu=meta,
        validation=verified,
        matched=all(x["answer"] and x["mask"] for x in verified),
        examples=shown,
        files=files,
        questions=QUESTIONS,
        agreement=same,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
