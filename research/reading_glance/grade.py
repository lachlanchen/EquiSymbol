"""Only the separately authenticated complete visual release may meet the key."""

from collections import Counter
import sys

import numpy as np

from research.document_eye import grade as old
from . import study as g
from .study import c, z

AGREE = "fceba2a6d88d6c46de7f425d45871c6d314bf3dafd545092f40f9d02b03d3ea4"
METRICS = ("lcs", "normalized", "literal", "seconds")
LEDGER = "grades.jsonl.gz"


def originals(pin):
    seal = g.read("seal", pin)
    record = g.read("generate", seal["generation"])
    assert (
        seal["verified"]
        and seal["files"] == record["files"]
        and seal["guide"] == record["guide"]
    )
    assert seal["checked"]["calls"] == record["calls"] == 7 * 256
    for key in (g.ANSWERS, g.INK):
        g.private(seal, key)
    rows = list(c.consume(g.W / g.ANSWERS, seal["files"][g.ANSWERS]))
    src, _, units, _ = g.enrollment(seal["guide"])
    assert len(rows) == len(units)
    for row, unit in zip(rows, units, strict=True):
        assert row["index"] == unit["index"] and row["source"] == unit["sha"]
        assert row["question"] == unit["ink"] and set(row["arms"]) == set(g.ARMS)
    return seal, rows, src, units


def credit(row, reference):
    a = row["answer"]
    delivered = a["text"] or ""
    text = delivered if a["valid"] else ""
    result = old.evaluate(text, reference, 0, 0, 0)
    return {k: result[k] for k in ("lcs", "normalized", "literal")} | dict(
        length=len(delivered),
        content=len(old.normalize(delivered)),
        stopped=a["valid"],
        words=len(delivered.split()),
        steps=len(a["feedback"]),
        status=a["stop"],
        positions=row["page_positions"],
        prompt=row["prompt_positions"],
        seconds=row["seconds"]["total"],
        writer=row["seconds"]["respond"],
        planning=row["seconds"]["planning"],
        framing=row["seconds"]["encode"],
    )


def agree(arms):
    a, b = arms["guided"], arms["wide"]
    left, right = a["answer"], b["answer"]
    one, two = left["text"] or "", right["text"] or ""
    usable = bool(
        left["valid"]
        and right["valid"]
        and a["bands"]["score"] > 0
        and a["view"] != b["view"]
        and old.normalize(one)
    )
    return bool(usable and old.normalize(one) == old.normalize(two)), bool(
        usable and one == two
    )


def scores(rows, refs, service):
    for i, (row, cost) in enumerate(zip(rows, service, strict=True)):
        arms = row["arms"]
        answers = refs[i]["answer"]
        assert i == cost["index"] and row["source"] == cost["photo"]
        target = "".join(answers)
        comparisons = {}
        for key, arm in arms.items():
            observed = credit(arm, target)
            # Charge a fresh invocation of the released front end through answer
            # readback (including image decode), also for the density control.
            # This is a sum of separately timed paths, not a concurrent benchmark.
            donor = service[(i + 1) % len(service)] if key == "other_p" else cost
            extra = (
                donor["seconds"]["through_readback"]
                if arm["bands"] is not None
                else 0.0
            )
            observed["seconds"] += extra
            observed["front"] = extra
            comparisons[key] = observed
        stable, exact = agree(arms)
        yield dict(
            index=i,
            source=row["source"],
            target=c.digest(target),
            length=len(old.normalize(target)),
            parts=len(answers),
            agree=stable,
            same=exact,
            arms=comparisons,
        )


def decision(pairs, summary):
    conditions = {}
    for k in ("whole", "density", "other_q", "other_p"):
        conditions[k] = pairs[k]["lcs"]["interval"][0] > 0
    conditions["complete"] = (
        summary["guided"]["normalized"] >= summary["whole"]["normalized"]
    )
    saving = {k: pairs["wide"][k]["interval"][0] > -0.02 for k in ("lcs", "normalized")}
    saving["faster"] = summary["guided"]["seconds"] < summary["wide"]["seconds"]
    return dict(
        primary=conditions,
        improved=all(conditions.values()),
        efficiency=saving,
        efficient=all(saving.values()),
    )


def summarize(rows):
    n = len(rows)
    draws = np.random.Generator(np.random.PCG64(g.SEED)).integers(0, n, (10000, n))
    values = {
        arm: {
            k: np.asarray([r["arms"][arm][k] for r in rows], np.float64)
            for k in rows[0]["arms"][arm]
            if k != "status"
        }
        for arm in g.ARMS
    }
    summary = {
        k: {a: float(v.mean()) for a, v in obs.items()}
        | dict(
            stops=dict(Counter(r["arms"][k]["status"] for r in rows)),
            exact_count=int(obs["normalized"].sum()),
            literal_count=int(obs["literal"].sum()),
            characters=int(obs["length"].sum()),
            whitespace_words=int(obs["words"].sum()),
            actions=int(obs["steps"].sum()),
            seconds_total=float(obs["seconds"].sum()),
            median=float(np.median(obs["seconds"])),
            p95=float(np.percentile(obs["seconds"], 95)),
        )
        for k, obs in values.items()
    }
    pairs = {}
    for arm in g.ARMS[1:]:
        metrics = {}
        for metric in METRICS:
            delta = values["guided"][metric] - values[arm][metric]
            ci = np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist()
            metrics[metric] = dict(
                delta=float(delta.mean()),
                interval=ci,
                more=int((delta > 0).sum()),
                equal=int((delta == 0).sum()),
                less=int((delta < 0).sum()),
            )
        pairs[arm] = metrics
    equal = np.array([r["agree"] for r in rows], bool)
    joint = {
        key: dict(
            n=int(mask.sum()),
            correct={
                arm: int(values[arm]["normalized"][mask].sum())
                for arm in ("guided", "wide")
            },
        )
        for mask, key in ((equal, "agree"), (~equal, "other"))
    }
    joint.update(
        identical=sum(r["same"] for r in rows),
        repeated_errors=joint["agree"]["n"] - joint["agree"]["correct"]["guided"],
        combined_seconds=summary["guided"]["seconds_total"]
        + summary["wide"]["seconds_total"],
    )
    return dict(
        questions=n,
        decision=decision(pairs, summary),
        summary=summary,
        pairs=pairs,
        agreement=joint,
    )


def main(pin, service_pin):
    t, b = g.start(
        "result",
        g.R / "grade.py",
        g.A / "agreement.md",
        g.path("seal"),
        g.path("generate"),
        z.path("service-cuda"),
        z.R / "grade.py",
    )
    c.check(g.A / "agreement.md", AGREE)
    closure, rows, src, units = originals(pin)
    speed = z.read("service-cuda", service_pin)
    assert speed["seal"] == closure["guide"] and speed["n"] == len(rows)
    traces = list(z.lines(speed, "service-cuda.gz"))
    refs = old.truth(src, units)
    lines = list(scores(rows, refs, traces))
    files = {LEDGER: c.rows(g.W / LEDGER, lines)}
    result = summarize(lines)
    print("decision", result["decision"], flush=True)
    g.publish(
        "result",
        t,
        b,
        files=files,
        seed=g.SEED,
        seal=pin,
        service=service_pin,
        service_parity=speed["same"],
        guide=closure["guide"],
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
