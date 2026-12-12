"""Check the selected policy after the ordinary automated image routing step.

Recount the complete prior ledger and use live CPU camera calls to check
the first instance of each outcome in every clean source. Publish no labels.
"""

from collections import Counter, defaultdict
import gzip
import time
import sys

import orjson
from PIL import Image

from radial.stream_uncoded import KeepInk, PIN
from radial.stream_unified import Model
from radial.stream_folio import Folio, Glyph
from research.fit_stream_readability import OUT, admission, costs
from research.stream_heritage import roster, TARGET, read, write, sha, EVIDENCE
from research.evaluate_stream_input import source_images, truth, HISTORY

SHORT = EVIDENCE / "optics/short.json"
CARD = EVIDENCE / "desk/model.json"
CHECK = "91abe75244f636ac4a00fb33b2d82d43582efc7c8e2e7c288cec99d8adbf7ddc"
LEDGER = "a135c7d20f632b0eddb4356076412209b9df93834df60c3d5663c3a3ee5c1b2b"
PATH = TARGET / "optical-held.jsonl.gz"


def first(policy):
    examples = {}
    methods = defaultdict(Counter)
    seen = set(r["c"] for r in roster("fit"))
    with gzip.open(PATH, "rb") as inp:
        for i, (r, (key, tag, ch)) in enumerate(zip(map(orjson.loads, inp), truth(), strict=True)):
            if (r["source"], r["tag"]) != (key, tag):
                raise ValueError("Wrong original image")
            new = tag in HISTORY and ch not in seen
            for kind, record in r["answers"].items():
                frame = record["frame"]
                right = frame["text"] == ch
                sign = frame.get("sign")
                reject = bool(sign and sign["score"] < policy.threshold)
                if sign and sign["prediction"] != frame["text"]:
                    raise ValueError("Unmatched sign suggestion")
                score = dict(
                    n=1,
                    before=int(right),
                    after=int(right and not reject),
                    retained=int(not reject),
                    proposed=int(bool(sign)),
                    proposed_right=int(bool(sign) and right),
                    kept_sign=int(bool(sign) and not reject),
                    kept_correct=int(bool(sign) and not reject and right),
                    switched=int(reject),
                    lost_right=int(reject and right),
                    removed_error=int(reject and not right),
                    unknown=int(new),
                    unknown_proposal=int(new and bool(sign)),
                    unknown_remaining=int(new and bool(sign) and not reject),
                    unknown_switch=int(new and reject),
                )
                for g in (tag, "historical" if tag in HISTORY else "ordinary"):
                    methods[kind + "/" + g].update(score)
                if kind == "clean":
                    cls = ("uncoded" if reject else "kept") if sign else "bypass"
                    examples.setdefault(
                        (tag, cls, "unseen" if new else "correct" if right else "wrong"),
                        (i, key, frame["text"], sign, reject),
                    )
    for k, v in methods.items():
        ref = read(SHORT)["groups"][k]
        if (v["n"], v["before"], v["proposed"], v["proposed_right"]) != (
            ref["n"],
            ref["exact"],
            ref["single"],
            ref["own_sign"],
        ):
            raise ValueError("Old aggregate changed")
    return methods, examples


def reread(policy, examples):
    chosen = {v[0]: (k, v) for k, v in examples.items()}
    t = time.perf_counter()
    out = []
    for i, (_, _, digest, pic) in enumerate(source_images()):
        if i not in chosen:
            continue
        key, (_, expected, text, sign, reject) = chosen[i]
        src = policy.agent.see(pic)
        trial = time.perf_counter()
        answered, events = policy.apply(src)
        dt = time.perf_counter() - trial
        proposal = getattr(src.seen.view, "sign", None)
        if digest != expected or src.seen.view.text != text or bool(events) != bool(sign):
            raise ValueError(f"Original camera changed on {i}")
        drift = None
        if proposal is not None:
            drift = abs(events[0].score - sign["score"])
            if events[0].assigned == reject or drift > 1e-4:
                raise ValueError("Threshold decision changed")
        if reject:
            raw = pic if isinstance(pic, Image.Image) else src.seen.original
            cell = answered.seen.folio.cells[0]
            assert cell.text is None and cell.suggested is None
            assert (
                answered.seen.view.text == "\ufffc" and getattr(answered.seen.view, "sign", None) is None
            )
            assert cell.rgba == raw.convert("RGBA").tobytes()
            assert (cell.width, cell.height) == raw.size
            readback = Folio.read(answered.seen.folio.framed(1))
            assert readback.cells[0].rgba == cell.rgba
            assert (
                policy.agent.joint.transfer(readback)[0].cells.fingerprint
                == answered.seen.folio.fingerprint
            )
            # Same event used as the second input. Never rewrite the prompt.
            second, review = policy.see("字", pic)
            assert review[0].position == "question" and second.seen.view.text == "字"
            assert second.question.folio.fingerprint == answered.seen.folio.fingerprint
        else:
            assert answered is src
        out.append(
            dict(
                group="/".join(key),
                image=expected,
                ordinal=i,
                score_diff=drift,
                prior=src.seen.folio.fingerprint,
                visible=answered.seen.folio.fingerprint,
                elapsed=dt,
            )
        )
    assert len(out) == len(chosen) == len(examples)
    unknown = Folio((Glyph.from_image(Image.new("RGBA", (5, 6), (18, 44, 55, 9))),))
    q, ev = policy.see(unknown)
    assert not ev and q.seen.folio.fingerprint == unknown.fingerprint
    assert not policy.see("甲骨文")[1]
    return dict(
        examples=out, count=len(out), elapsed=time.perf_counter() - t, typed_and_raw_unchanged=True
    )


def main(result):
    t = time.perf_counter()
    admission()
    path = OUT / "applied.json"
    inputs = [
        SHORT,
        PATH,
        OUT / "result.json",
        CARD,
        OUT / "confidence.json",
        "radial/stream_uncoded.py",
        "radial/stream_unified.py",
        "research/evaluate_stream_input.py",
        "research/check_stream_uncoded.py",
        TARGET / "test.jsonl",
        TARGET / "fit.jsonl",
    ]
    refs = {str(k): sha(k) for k in inputs}
    if (
        path.exists()
        or sha(OUT / "result.json") != result
        or read(OUT / "result.json")["choice"] != "probability"
        or sha(CARD) != CHECK
        or sha(SHORT) != LEDGER
        or sha(PATH) != read(SHORT)["ledger"]
        or sha(OUT / "confidence.json") != PIN
    ):
        raise ValueError("Wrong previously frozen camera")
    agent, card = Model.load(CARD, expected=CHECK, with_shelf=False, books=False)
    try:
        policy = KeepInk.attach(agent, card)
        methods, examples = first(policy)
        replay = reread(policy, examples)
        assert refs == {str(k): sha(k) for k in inputs}
        write(
            path,
            dict(
                source=result,
                files=refs,
                threshold=policy.threshold,
                archive=methods,
                native=replay,
                timing=costs(t),
            ),
        )
        print(sha(path), replay["count"], methods["clean/historical"], methods["clean/ordinary"])
    finally:
        agent.close()


if __name__ == "__main__":
    main(sys.argv[1])
