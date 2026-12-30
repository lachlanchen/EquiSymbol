"""Expose only authored question ink and the model's short proposals."""

from zipfile import ZipFile
import sys
from . import study as s, delivery, whole, actual
from .study import c


def select(panel):
    rows = panel["conditions"]["photo"]["records"]
    assert len(rows) == 24
    for truth in (True, False):
        case = next((r for r in rows if r["answer_match"] == truth), None)
        if case is not None:
            yield ("hit" if truth else "miss"), case


def main(pin):
    t, b = s.begin(
        "examples",
        s.R / "examples.py",
        s.R / "actual.py",
        s.R / "whole.py",
        s.R / "delivery.py",
        c.check(s.path("actual"), pin),
    )
    results = s.read("actual", pin)
    source = s.read("whole", results["source"])
    group = list(whole.original())
    rows = actual.close(source, whole.MATERIAL, whole.LEDGER, group, False)
    doc = c.read(s.path("questions"), delivery.QUESTION)
    b.update(c.pins([s.path("whole"), s.path("questions")]))
    samples = {}
    files = {}
    with ZipFile(s.W / whole.MATERIAL) as z:
        for kind, case in select(results):
            j, k = case["paper"], case["index"]
            paper = doc["documents"][j]
            row = next(
                v
                for v in rows
                if v["source"] == paper["digest"]
                and v["index"] == k
                and v["kind"] == "photo"
            )
            record = row["record"]
            sample = dict(
                source=paper["source"],
                paper=j,
                number=k,
                question=paper["prompts"][k],
                credit=case,
                query=None,
                reply=None,
                pages=[],
            )
            if record:
                sample["query"] = record["question"]["text"]
                sample["pages"] = [x["page"] for x in record["hits"]]
                if record["reply"]:
                    sample["reply"] = record["reply"]["proposed"]["text"]
                for name in (
                    "question.png",
                    "question.eqg",
                    "answer.png",
                    "answer.eqg",
                ):
                    h = record["hashes"].get(name)
                    if h is None:
                        continue
                    data = z.read(h)
                    assert c.digest(data) == h
                    # Keep the original cropped book and the returned locations private.
                    target = s.A / "examples" / kind / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    files[str(target.relative_to(s.A))] = c.install(
                        target, lambda out: out.write(data)
                    )
            samples[kind] = sample
    c.verify({s.A / name: h for name, h in files.items()})
    s.finish("examples", t, b, files=files, examples=samples)


if __name__ == "__main__":
    main(sys.argv[1])
