"""Read fully scanned spreads with the current release, inspection set only."""

from __future__ import annotations
import regex
from collections import Counter
from rapidfuzz.distance import Levenshtein
import sys
import time
from research.stream_ancient_material import (
    dev,
    inputs,
    normalized,
    PUBLIC,
    LOCAL,
    sha,
    read,
    write,
    cpu,
    receipt,
    key,
)
from research.emit_stream_inline import CARD, BASE, OPTICS
from research.stream_exam_kit import save_rows
from radial.stream_unified import Model


def ideographs(s):
    return "".join(regex.findall(r"\p{Unified_Ideograph}", normalized(s)))


def tally(a, b):
    aa = Counter(a)
    bb = Counter(b)
    return dict(
        n=len(a),
        given=len(b),
        edits=Levenshtein.distance(a, b),
        shared=sum((aa & bb).values()),
        exact=(a == b),
    )


def metric(label, text):
    return {
        tag: tally(f(label), f(text))
        for tag, f in [("raw", str), ("standard", normalized), ("han", ideographs)]
    }


def scores(rows):
    results = {}
    for tag in ["raw", "standard", "han"]:
        x = Counter()
        for score in rows:
            x.update(score[tag])
        results[tag] = dict(
            x, cer=x["edits"] / max(1, x["n"]), f1=2 * x["shared"] / max(1, x["n"] + x["given"])
        )
    return results


def load():
    if sha(CARD) != BASE or sha(PUBLIC.parent / "optical-lock.json") != OPTICS:
        raise ValueError("Camera inputs changed")
    return Model.load(CARD, expected=BASE, books=False, with_shelf=False)[0]


def camera(agent, raw):
    try:
        got = agent.camera(raw)
        got.verify()
        return got, None
    except ValueError as e:
        return None, str(e)


def main(pin):
    t = time.perf_counter()
    cg = cpu()
    assert read(LOCAL / "dev-verified.json")["roster"] == pin
    out = PUBLIC / "diagnosis.json"
    assert not out.exists()
    engine = load()
    saved = []
    try:
        for (x, raw), (r, _, _, target) in zip(inputs(pin, "dev"), dev(pin), strict=True):
            assert r == x
            tic = time.perf_counter()
            doc, error = camera(engine, raw)
            elapsed = time.perf_counter() - tic
            msg = doc.view.text if doc else ""
            match = metric(target, msg)
            saved.append(
                dict(
                    id=r["ordinal"],
                    input=x["image"],
                    message=msg,
                    sha=key(msg),
                    elapsed=elapsed,
                    vertical=doc.view.orientation.vertical if doc else None,
                    angle=doc.view.orientation.turns if doc else None,
                    count=len(doc.folio) if doc else 0,
                    boxes=sum(g.box is not None for g in doc.folio.cells) if doc else 0,
                    score=match,
                    error=error,
                )
            )
            z = match["standard"]
            print(
                x["ordinal"],
                len(msg),
                z["n"],
                round(z["edits"] / z["n"], 4),
                saved[-1]["vertical"],
                round(elapsed, 3),
            )
    finally:
        engine.close()
    tots = scores([x["score"] for x in saved])
    hidden = save_rows(LOCAL / "dev-original.jsonl.gz", saved)
    write(
        out,
        dict(
            study=pin,
            code=sha(__file__),
            model=BASE,
            optics=OPTICS,
            rows=len(saved),
            scores=tots,
            vertical=sum(bool(r["vertical"]) for r in saved),
            errors=sum(r["error"] is not None for r in saved),
            private=hidden,
            cost=receipt(cg, t),
        ),
    )
    print("terminal", sha(out), tots)


if __name__ == "__main__":
    main(sys.argv[1])
