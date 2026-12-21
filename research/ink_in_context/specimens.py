"""Release only K49 responses at verified glyph addresses, with real errors retained."""

from pathlib import Path
import io
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

from PIL import Image
from radial.stream_folio import png
from . import compose, grade, produce
from .study import E, R, c, receive, admission, publish

ART = E / "specimens"
READERS = ("predict", "transfer")
ORDERS = ("first", "second")


def pick(ledger):
    slots = {}
    for lang in ("en", "zh"):
        pool = [
            row for row in ledger if row["lang"] == lang and row["source"] == "four"
        ]
        names = {
            "success": lambda ok, base: ok,
            "choice_error": lambda ok, base: not ok,
            "gain": lambda ok, base: ok and not base,
            "loss": lambda ok, base: base and not ok,
        }
        for name, accept in names.items():
            cases = [
                r["i"]
                for r in pool
                if (name != "choice_error" or r["available"])
                and accept(*(r["arms"][k]["all"] for k in READERS))
            ]
            slots[lang + "_" + name] = cases[0] if cases else None
    return slots


def inspect(out, ref, hit, z, root, files):
    if hit is None:
        assert out["stop"] == "abstain" and out["png"] is None
        return dict(role=None, status="abstained")
    if hit < 0:
        return dict(role=hit, status="other cut withheld")
    sign = ref[hit]
    name = out["png"] + ".png"
    b = z.read(name)
    assert c.digest(b) == out["png"] and out["ink"] == sign["key"]
    with Image.open(io.BytesIO(b)) as x:
        assert png(x) == b
        pos = produce.layer.grey(x)
        assert compose.press.signature(pos) == sign["key"]
    files[name] = out["png"]
    if not (root / name).exists():
        (root / name).write_bytes(b)
    return dict(
        role=hit,
        status="quotation",
        png=out["png"],
        eqg=out["eqg"],
        opaque=out["opaque"],
        index=sign["original"],
    )


def publish_examples(pin, plan):
    t = admission("display")
    c.check(E / "specimens.md", plan)
    recount = receive("recount", pin)
    source = receive("result", recount["main"])
    _, public, answers, truth = grade.closed(source["freeze"], source["replicas"])
    ledger = list(c.consume(E / "grades.jsonl.gz", source["grades"]))
    assert len(ledger) == len(public) == 594
    slots = pick(ledger)
    selected = sorted(set(x for x in slots.values() if x is not None))
    files = {}
    data = []
    if ART.exists():
        raise FileExistsError(ART)
    with TemporaryDirectory(dir=E) as tmp:
        dest = Path(tmp) / "examples"
        dest.mkdir()
        with ZipFile(produce.OUT / produce.FILES[1]) as z:
            for i in selected:
                obs = ledger[i]
                assert (
                    obs["i"] == i
                    and obs["source"] == "four"
                    and obs["lang"] in ("zh", "en")
                )
                trials = {}
                for name in READERS:
                    columns = []
                    for j, mode in enumerate(ORDERS):
                        blank = answers[i]["methods"][mode]["views"]["frame"]
                        for k, turn in enumerate(blank):
                            out = turn["arms"][name]
                            hit = obs["arms"][name]["roles"][j * 2 + k]
                            entry = inspect(out, truth[i][mode], hit, z, dest, files)
                            columns.append(
                                dict(view=mode, question=k, correct=hit == k, **entry)
                            )
                    assert (
                        all(f["correct"] for f in columns) == obs["arms"][name]["all"]
                    )
                    trials[name] = columns
                data.append(
                    dict(
                        i=i,
                        lang=obs["lang"],
                        available=obs["available"],
                        key=obs["key"],
                        views=public[i]["images"],
                        methods=trials,
                    )
                )
        dest.rename(ART)
    publish(
        "display",
        dict(
            plan=plan,
            recount=pin,
            result=recount["main"],
            index=slots,
            examples=data,
            files=files,
        ),
        t,
        E / "specimens.md",
        E / "recount.json",
        R / "specimens.py",
        *(ART / k for k in files),
    )


if __name__ == "__main__":
    publish_examples(*sys.argv[1:])
