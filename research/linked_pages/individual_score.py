"""Require real application output and validate both public and private drawings."""

from collections import Counter, defaultdict
import sys
from zipfile import ZipFile

from . import individual as s, messages as m, scoring as assess
from .individual import E, C, OUT, c, p, closure, ARMS, sources, r, DEMO

RESULT = E / "individual-score.json"


def verify_note(arm, name, example, weights):
    folder = OUT / arm / "browser"
    directory = folder / name
    actual = c.read(directory / "reply.json")
    assert actual["model"]["adapter"] == weights
    for f, value in actual["files"].items():
        c.check(directory / f, value)
    assert actual["stop"] == example["stop"] and actual["text"] == example["text"]
    assert actual["files"]["answer.eqg"] == example["answer"]
    assert actual["files"]["question/glyphs.eqg"] == example["request"]
    c.check(folder / (name + ".png"), example["screen"])
    if not name.endswith("reversed") and "same_packet" not in example:
        raise ValueError("Missing request reopening check")
    return example["same_api"] and example.get("same_packet", True)


def compare(run, old, arm, rows):
    initial = {
        a["id"]: a
        for a in closure.records(old, assess.TEST, arm)
        if a["task"] in sources.HOLD and a["section"] == "pair"
    }
    home = OUT / arm
    written = c.consume(
        home / "answers.jsonl.gz", run["files"][arm + "/answers.jsonl.gz"]
    )
    seen, records, parity = set(), {}, Counter()
    calls = run["arms"][arm]["times"]
    with ZipFile(home / "answers.zip") as z:
        for item, here in zip(s.chosen(rows), written, strict=True):
            out = r.replay(z, here, seen)
            key = item["id"]
            if (here["id"], here["task"], here["language"]) != (
                key,
                item["task"],
                item["language"],
            ) or key in records:
                raise ValueError("Changed receipt or duplicate")
            batch = initial[key]
            assert (item["message"]["ink"], item["n"]) == (
                batch["prompt"]["ink"],
                batch["prompt"]["n"],
            )
            assert len(out.feedback) <= here["limit"] == p.LIMIT
            assert here["view"]["positions"] == item["n"]
            records[key] = here["record"]
            parity.update(
                record=int(here["record"] == batch["record"]),
                earlier_marks=int(here["marks"] == batch["marks"]),
                displayed=int(here["packet"] == batch["packet"]),
                text=int(here["record"]["text"] == batch["record"]["text"]),
                stop=int(here["record"]["stop"] == batch["record"]["stop"]),
                feedback=int(here["record"]["feedback"] == batch["record"]["feedback"]),
            )
        assert set(z.namelist()) == {h + ".eqg" for h in seen}
        assert len(z.namelist()) == calls["packets"] == len(seen)
    assert records.keys() == initial.keys() and len(records) == calls["calls"] == 800
    assert sum(len(v["feedback"]) for v in records.values()) == calls["steps"]
    return records, parity


def grades(cases, raw, labels, candidate):
    if set(raw) != {"predict", candidate}:
        raise ValueError("Need both model outputs")
    records = []
    summary = {}
    for split in sources.HOLD:
        by = defaultdict(list)
        batch = [q for q in cases if q["task"] == split and q["section"] == "pair"]
        for row in batch:
            refs = [
                {m.normalize(y) for y in labels[x["id"]] if m.normalize(y)}
                for x in row["pages"]
            ]
            arm = {}
            for k in raw:
                scores = []
                for x, v in m.DIRECTIONS:
                    rec = raw[k][f'{row["index"]}/{x}{v}']
                    scores.append(assess.judge(rec, m.ordered(refs, x, v)))
                arm[k] = assess.quartet(scores)
            by[row["cluster"]].append((row["language"], arm))
            records.append(dict(index=row["index"], arms=arm))
        if len(by) != 50 or any([k for k, _ in g] != ["en", "zh"] for g in by.values()):
            raise ValueError("Expected both languages throughout")
        primary = {}
        metrics = {}
        for arm in raw:
            totals = [x[arm] for g in by.values() for _, x in g]
            vec = [sum(r[arm]["all_correct"] for _, r in g) / 2 for g in by.values()]
            primary[arm] = vec
            metrics[arm] = assess.arm_totals(totals, "pair", True) | dict(
                all_eight=vec.count(1),
                fraction=sum(vec) / len(vec),
                languages={
                    key: sum(
                        r[arm]["all_correct"]
                        for g in by.values()
                        for lang, r in g
                        if lang == key
                    )
                    for key in ("en", "zh")
                },
            )
        summary[split] = dict(
            arms=metrics, paired=assess.paired(primary[candidate], primary["predict"])
        )
    return summary, records


def run(pin):
    tick = c.start()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    meta = c.read(s.SEAL, pin)
    c.verify(meta["bindings"])
    old = closure.closed(meta["source"])
    original = c.read(E / "result.json", meta["bindings"][str(E / "result.json")])
    candidate = s.qualify(old, original, meta["source"])
    if not candidate == meta["selection"] or old["weights"] != meta["weights"]:
        raise ValueError("Wrong comparison")
    assert meta["files"] == s.all_files(OUT)
    assert set(meta["arms"]) == set(ARMS)
    panel = p.meta(old["inputs"])
    prompts = list(c.consume(p.ROOT / p.FILES[2], panel["files"][p.FILES[2]]))
    parity, raw, public = {}, {}, {}
    for k in ARMS:
        assert meta["arms"][k]["model"]["adapter"] == meta["weights"][k]
        examples = meta["arms"][k]["notes"]
        assert set(examples) == set(DEMO)
        public[k] = {
            name: verify_note(k, name, x, meta["weights"][k])
            for name, x in examples.items()
        }
        if candidate and k in ("predict", candidate):
            raw[k], parity[k] = compare(meta, old, k, prompts)
        else:
            assert meta["arms"][k]["times"] is None
    summary, private = {}, None
    if candidate:
        # The two sets of 800 are complete and the actual packets have been read.
        cases, _ = sources.inputs(panel["sources"], "held")
        labels = {
            k: v for split in sources.HOLD for k, v in assess.receipt_labels(split)
        }
        summary, scores = grades(cases, raw, labels, candidate)
        private = c.rows(s.W / "individual-grades.jsonl.gz", scores)
        assert list(c.consume(s.W / "individual-grades.jsonl.gz", private)) == scores
    approve = bool(
        candidate
        and all(v["paired"]["lower"] > 0 for v in summary.values())
        and all(all(y.values()) for y in public.values())
    )
    result = dict(
        bindings={
            str(s.SEAL): pin,
            **c.pins([C / "individual_score.py", C / "scoring.py", C / "messages.py"]),
        },
        candidate=candidate,
        weights=meta["weights"],
        browser=public,
        compared_to_batch=parity,
        results=summary,
        score_rows=private,
        eligible_for_two_pages=approve,
        cost=c.cost(tick),
    )
    print("verified", c.save(RESULT, result), candidate, approve, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
