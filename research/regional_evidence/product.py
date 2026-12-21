"""Cross-check released region glyphs for every prespecified public request."""

import sys
from time import perf_counter
from pathlib import Path
import numpy as np
from equisymbol import read_region as api, answer_with_region as base
from equisymbol.visual_dialogue import (
    reading,
    regional_evidence as e,
    answer_region as r,
)
from radial.ilm.tokens import Pieces
from research.answer_region import study as old, product as prior, writer
from research.visual_dialogue import common as c
from . import study as s, emit


def collect(reader, records, folder, alias, printed, files):
    details = {}
    stamp = None
    for mode, obj in records.items():
        where = folder / mode
        meta = obj.save(where)
        digest = prior.check(where, meta)
        if stamp is None:
            stamp = meta["answer"]
        if meta["answer"] != stamp:
            raise ValueError("Changed answer between masks")
        info = meta["region"]
        details[mode] = dict(
            area=info["area"], box=info["box"], pixel=digest, tiles=len(info["tiles"])
        )
        if printed:
            keep = ["mask.png"]
            if info["area"]:
                keep += ["region.png", *(t["file"] for t in info["tiles"])]
            for name in keep:
                f = c.check(where / name, meta["files"][name])
                target = s.A / "examples" / alias / mode / name
                if target.exists():
                    c.check(target, meta["files"][name])
                else:
                    c.install(target, lambda stream: stream.write(f.read_bytes()))
                target.chmod(0o644)
                files[str(target)] = c.sha(target)
    return details, c.orjson.loads(c.orjson.dumps(stamp))


def replay(reader, weights, prior_info):
    gallery = {}
    files = {}
    optical = api.Reader(reader, e.NEW)

    def one(key, prompt, photo, full=True, **options):
        start = perf_counter()
        items, obs, hw = optical.inspect(prompt, page=photo, **options)
        elapsed = perf_counter() - start
        reply = items[e.PRIMARY].reading.reply
        size = reply.turn.page.picture().size
        expected, _, _, _ = emit.predict(optical.models, weights, obs, hw, size)
        for mode in ("after", "paired", "after_ratio"):
            tag = mode.split("_")[0]
            p = r.solve(obs, hw, weights[tag], tag)
            target = api.Surface(p.probability, expected[mode])
            items[mode] = api.RegionAnswer(
                base.Reading(reply, target, c.sha(old.WEIGHT)), mode
            )
        if not all(
            np.array_equal(v.reading.estimate.mask, expected[k])
            for k, v in items.items()
        ):
            raise ValueError("Serving choices differ")
        details, answer = collect(
            reader, items, s.W / "product" / key, key, full, files
        )
        if full:
            prev = prior_info["examples"][key]
            if answer != prev["answer"] or details["paired"]["pixel"] != prev["mask"]:
                raise ValueError("Public example changed")
        gallery[key] = dict(
            models=details,
            answer=answer,
            seconds=elapsed,
            grid=list(hw),
            observation=c.digest(obs.astype("<f2").tobytes()),
        )

    cup = prior.CUP.read_bytes()
    for i, question in enumerate(prior.QUESTIONS, 1):
        one(str(i), question, cup if i <= 3 else prior.DOC.read_bytes())
    home = prior.PUBLIC / "1"
    one(
        "glyphs",
        reading.opaque((home / "question/glyphs.eqg").read_bytes()),
        cup,
        False,
        phrase=False,
    )
    one("image", (home / "question.png").read_bytes(), cup, False, phrase=False)
    ids = reader.proc.tokenizer.encode(prior.QUESTIONS[0], add_special_tokens=False)
    one("tokens", Pieces.partner(ids), cup, False)
    one("typed", prior.QUESTIONS[0], cup, False, typed=True)
    root = gallery["1"]
    comparisons = {}
    for key in ("glyphs", "image", "tokens", "typed"):
        item = gallery[key]
        comparisons[key] = dict(
            answer=root["answer"] == item["answer"],
            all_masks=root["models"] == item["models"],
            observation=root["observation"] == item["observation"],
        )
    return gallery, files, comparisons


def main(pin):
    begin = s.start("product", True)
    verified = s.read("recount", pin)
    score = s.read("result", verified["result"])
    closed = s.read("seal", score["seal"])
    info = s.trained(closed["fit"])
    last = old.read("product", s.PRODUCT)
    c.verify(last["files"])
    if (
        not verified["passed"]
        or last["questions"] != list(prior.QUESTIONS)
        or last["recount"] != s.PREVIOUS
    ):
        raise ValueError("Previous public requests required")
    weights = r.coefficients(
        c.check(
            old.WEIGHT,
            old.read("fit", last["bindings"][str(old.path("fit"))])["weights"],
        )
    )
    bound = s.bind(
        "product",
        s.path("recount"),
        s.path("fit"),
        s.R / "emit.py",
        old.path("product"),
        old.path("fit"),
        old.WEIGHT,
        old.R / "product.py",
        old.R / "writer.py",
        old.A / "examples.md",
        prior.CUP,
        prior.DOC,
        *(s.weight(m) for m in e.MODES),
        *old.NET,
        Path("equisymbol/read_region.py"),
        Path("equisymbol/answer_with_region.py"),
    )
    gpu = {}
    with writer.opened(gpu, info["ink"]) as reader:
        rows, files, agreement = replay(reader, weights, last)
    c.verify(files)
    s.release(
        "product",
        begin,
        bound,
        fit=closed["fit"],
        recount=pin,
        original=s.PRODUCT,
        questions=prior.QUESTIONS,
        examples=rows,
        agreement=agreement,
        gpu=gpu,
        files=files,
        cuts=sum(len(k["models"]) for k in rows.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
