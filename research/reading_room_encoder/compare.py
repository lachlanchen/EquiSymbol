"""Replay every selected visual action and reconstruct the serial comparison."""

import sys
from zipfile import ZipFile
import numpy as np

from equisymbol.document_eye import conversation, loan, pages, shelf
from research.reading_shelf import write, order, native
from research.reading_glance import seal
from . import trial, study as a
from .study import c, v

STAGE = "result"


def read_prior(pin):
    checked = v.read("recount", pin)
    assert checked["verified"]
    report = v.read("result", checked["result"])
    issued = v.read("write", report["source"])
    ranked = v.read("order", issued["order"])
    assert ranked["vectors"] == loan.PIN
    raw = v.read("native", ranked["native"])
    scores = v.arrays(raw, native.SCORES)["full"]
    orders = v.arrays(ranked, order.FILE)
    cards = list(v.rows(issued, write.REQUESTS))
    vec, ids = order.vectors(v.read("vectors", loan.PIN), "books")
    base, _, cues, _, questions, cache, _ = write.inputs(
        issued["order"], issued["previous"]
    )
    return scores, orders, cards, vec, ids, base, cues, questions, cache


def prior_item(cards, cache, i, k):
    selected = cards[i]["logical"][k]
    rec = cards[i]["sent"][selected["rgb"]]
    item = rec["issued"] if "issued" in rec else cache[i]["physical"][rec["reused"]]
    assert item["source"] == selected["rgb"]
    return item["record"]


def recorded(bank, names, prefix, files):
    out = {}
    for k, h in files.items():
        addr = prefix + k
        assert addr not in names
        names.add(addr)
        data = bank.read(addr)
        assert c.digest(data) == h
        out[k] = data
    return out


def verify(run, pin):
    features, orders, cards, vec, ids, base, cues, questions, cache = read_prior(pin)
    raw = a.rows(run, trial.DATA)
    with np.load(a.file(run, trial.PAGES), allow_pickle=False) as r:
        scores = r["values"]
        seq = r["orders"]
        values = r["vectors"]
    assert (
        seq.shape == scores.shape == (36, 5657)
        and values.shape == (36, 2048)
        and len(raw) == 36
    )
    names = set()
    outcomes = []
    with ZipFile(a.file(run, trial.INK)) as bank:
        for j, row in enumerate(raw):
            i = a.FIRST[j // 2]
            k = a.SPEC[j % 2]
            kind = k.split("_")[-1]
            assert row["i"] == i and row["mode"] == k
            assert c.digest(cues[i]) == row["typed"] == ids["typed"][i]
            assert row["query"] == ids["picture"][i] == questions[i]
            if not j % 2:
                ask = recorded(bank, names, f"{i}/", row["source"])
                assert pages.identity(pages.photo(ask["ask.png"])) == questions[i]
            expected = orders["global"][i, v.MODES.index(k)]
            source = cards[i]["logical"][k]
            predicted = row["first"]
            here = int(expected[0])
            assert ids["pages"][here] == source["rgb"] and here == source["offset"]
            assert np.array_equal(np.sort(seq[j]), np.arange(5657))
            assert predicted["rgb"] == ids["pages"][int(seq[j, 0])]
            dense = vec["pages"] @ vec[kind][i]
            earlier = shelf.fused(features[i], dense) if kind == "typed" else dense
            assert np.array_equal(np.argsort(-earlier, kind="stable"), expected)
            note = dict(
                order=bool(np.array_equal(seq[j], expected)),
                first=bool(seq[j, 0] == here),
                tied=int((earlier == earlier.max()).sum()) == row["ties"],
                rgb=predicted["rgb"] == source["rgb"],
                score=float(abs(scores[j] - earlier).max()),
                vector=float(abs(values[j] - vec[kind][i]).max()),
                seconds=row["timing"]["search"],
                stage_s=row["timing"]["vector"]["stage_s"],
                stage_bytes=row["timing"]["vector"]["bytes"],
            )
            if i % 8 == 0:
                prior = prior_item(cards, cache, i, k)
                info = row["wide"]["record"]
                content = recorded(bank, names, f"{i}/{k}/", row["wide"]["files"])
                cropped = {n: content[n] for n in conversation.CORE}
                reduced = dict(info, files={n: info["files"][n] for n in cropped})
                assert (
                    pages.identity(pages.photo(content["view.png"]))
                    == predicted["rgb"]
                    == info["view"]
                )
                assert (
                    info["budget"] == prior["budget"] == 2560
                    and info["question"] == prior["question"] == questions[i]
                )
                note["steps"] = seal.replay(reduced, cropped)
                note["reply"] = (
                    prior["answer"] == reduced["answer"]
                    and prior["files"] == reduced["files"]
                )
                note["total_s"] = row["timing"]["end_to_end"]
                if kind == "typed":
                    live = row["ordinary"]
                    data = recorded(bank, names, f"{i}/ordinary/", live["sha256"])
                    assert (
                        live["page"]["rgb"]
                        == predicted["rgb"]
                        == pages.identity(pages.photo(data["page.png"]))
                    )
                    note["regular"] = conversation.replay(
                        live, {k: data[k] for k in conversation.CORE}
                    )
                    note["natural"] = live["answer"]["valid"]
                    note["ordinary_s"] = live["seconds"]
            outcomes.append(note)
        assert set(bank.namelist()) == names and len(names) == len(bank.namelist())
    return outcomes


def summary(rows):
    def cost(group, key):
        return v.timing([x for x in group if key in x], key=key)

    assert len(rows) == 36
    return dict(
        total=len(rows),
        orders=sum(x["order"] for x in rows),
        top=sum(x["first"] for x in rows),
        ties=sum(x["tied"] for x in rows),
        pages=sum(x["rgb"] for x in rows),
        identical=sum(x["vector"] == 0 for x in rows),
        max_score_error=max(x["score"] for x in rows),
        max_vector_error=max(x["vector"] for x in rows),
        complete_rank_checks=5657 * len(rows),
        stage_bytes=max(x["stage_bytes"] for x in rows),
        decisions=sum(x.get("steps", 0) for x in rows),
        answers=sum(bool(x.get("reply")) for x in rows),
        conversations=sum("regular" in x for x in rows),
        natural=sum(bool(x.get("natural")) for x in rows),
        conversation_steps=sum(x.get("regular", 0) for x in rows),
        chat=cost(rows, "ordinary_s"),
        timing={
            mode: {k: cost(rows[i::2], k) for k in ("seconds", "stage_s", "total_s")}
            for i, mode in enumerate(a.SPEC)
        },
        match=all(
            x["order"]
            and x["first"]
            and x["tied"]
            and x["rgb"]
            and x.get("reply", True)
            for x in rows
        )
        and sum("reply" in x for x in rows) == 18,
    )


def main(pin, prior):
    t, bind = a.begin(
        STAGE,
        a.R / "compare.py",
        a.R / "trial.py",
        a.path("trial"),
        a.path("index"),
        a.S / "conversation.py",
        v.R / "order.py",
        v.R / "write.py",
        v.path("recount"),
        v.path("write"),
        v.path("order"),
        v.path("result"),
        "research/reading_glance/seal.py",
    )
    run = a.read("trial", pin)
    index = a.read("index", run["index"])
    assert (
        index["source"] == loan.PIN
        and index["reader"] == c.read(a.b.path("books"))["reader"]
    )
    rows = verify(run, prior)
    assert (
        sum("steps" in x for x in rows) == 18 and sum("regular" in x for x in rows) == 9
    )
    report = summary(rows)
    data = "comparison.gz"
    files = {data: c.rows(a.W / data, rows)}
    print("identical", report["orders"], report["answers"], flush=True)
    a.publish(STAGE, t, bind, trial=pin, previous=prior, files=files, verified=report)


if __name__ == "__main__":
    main(*sys.argv[1:])
