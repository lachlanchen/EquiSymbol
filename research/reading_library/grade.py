"""A joint success must name the publisher's page and reproduce its answer."""

from collections import Counter
import sys
import numpy as np
from research.document_eye import grade as base
from . import study as b, retrieval, write, gate, search, patch
from .study import c

CHECKS = "judgments.gz"


def review(pin, rank_pin):
    confirmation = b.read("gate", pin)
    rank = b.read("retrieval", rank_pin)
    saved, old, model, roster, units, _, data = gate.records(confirmation["write"])
    assert (
        confirmation["files"] == saved["files"]
        and confirmation["verified"]["physical"] == saved["physical"]
    )
    assert confirmation["seal"] == rank["seal"] == saved["seal"]
    pictures = list(b.rows(model, search.IMAGES))
    queries = list(b.rows(model, search.QUERIES))
    patches = list(b.rows(old, patch.ROWS))
    # The publisher's answer first enters the comparison here.
    truth = base.truth(roster, units[: write.K])
    for i, case in enumerate(data):
        target = "".join(truth[i]["answer"])
        arms = {}
        for key, v in case["arms"].items():
            output = case["physical"][v]
            physical = output["record"]
            response = physical["answer"]
            text = (response["text"] or "") if response["valid"] else ""
            grade = base.evaluate(text, target, 0, 0, 0)
            page = output["page"]
            correct = int(page == units[i]["page"])
            extra = (
                queries[i]["seconds"]
                if key in ("full", "bigram")
                else patches[i]["query"]["seconds"]
                if key == "patch"
                else 0.0
            )
            arms[key] = dict(
                page=correct,
                normalized=grade["normalized"],
                literal=grade["literal"],
                joint=correct * grade["normalized"],
                lcs=grade["lcs"],
                stop=response["stop"],
                stopped=response["valid"],
                response_s=output["seconds"],
                seconds=output["seconds"] + extra,
                observation_s=pictures[page]["seconds"],
                writer_s=physical["seconds"]["respond"],
                complete_support=physical["trace"]["full"],
                answer=c.digest(text),
            )
        yield dict(index=i, source=case["source"], target=c.digest(target), arms=arms)


def aggregate(rows):
    n = len(rows)
    scores = {}
    metrics = ("page", "joint", "normalized", "literal", "lcs", "seconds")
    summary = {}
    for key in write.ARMS:
        d = [row["arms"][key] for row in rows]
        items = {k: np.array([item[k] for item in d]) for k in metrics}
        scores[key] = items
        complete = sum(item["complete_support"] for item in d)
        summary[key] = dict(
            **{
                k: int(v.sum()) for k, v in items.items() if k not in ("lcs", "seconds")
            },
            stops=dict(Counter(r["stop"] for r in d)),
            stopped=sum(r["stopped"] for r in d),
            lcs=float(items["lcs"].mean()),
            seconds=float(items["seconds"].sum()),
            median_s=float(np.median(items["seconds"])),
            mean_s=float(items["seconds"].mean()),
            writer_s=sum(v["writer_s"] for v in d),
            full_support=complete,
            full_support_wrong=sum(
                v["complete_support"] and not v["normalized"] for v in d
            ),
            page_misses=n - int(items["page"].sum()),
            right_page_wrong_answer=int(items["page"].sum() - items["joint"].sum()),
            right_answer_wrong_page=int(
                items["normalized"].sum() - items["joint"].sum()
            ),
        )
    idx = retrieval.draws(n)
    comparisons = {}
    for key in ("bigram", "patch", "other_p", "wide", "guided"):
        left, right = ("guided", "wide") if key == "guided" else ("full", key)
        comparisons[left + "-" + right] = {
            k: retrieval.paired(scores[left][k], scores[right][k], idx) for k in metrics
        }
    gain = all(
        comparisons["full-" + key]["joint"]["limits"][0] > 0
        for key in ("bigram", "patch", "other_p")
    )
    return dict(n=n, summary=summary, comparisons=comparisons, joint_gain=gain)


def main(pin, rank_pin):
    tick, bound = b.start(
        "result",
        b.R / "grade.py",
        b.path("gate"),
        b.path("retrieval"),
        b.R / "gate.py",
        b.R / "retrieval.py",
        b.R / "write.py",
        b.path("write"),
        "research/document_eye/grade.py",
    )
    data = list(review(pin, rank_pin))
    report = aggregate(data)
    assert len(data) == write.K
    files = {CHECKS: c.rows(b.W / CHECKS, data)}
    print(dict((key, m["joint"]) for key, m in report["summary"].items()), flush=True)
    b.publish(
        "result",
        tick,
        bound,
        gate=pin,
        rank=rank_pin,
        seed=b.SEED,
        draws=10000,
        files=files,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
