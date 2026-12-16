"""Reserve the remaining unseen sentences and bind the complete learning order."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from research.stream_legend import read, write, sha
from research.glyph_law.student import reserve as latest, engine as compact
from research.glyph_law.student.reserve import prior, base
from research.emit_stream_inline import cpu, receipt

PUBLIC = Path("evidence/stream-v1/context-writing/")
LOCAL = Path(".local/stream-v1/context-writing/")
REGISTER = PUBLIC / "protocol.md"
PROTOCOL = "1fb2927ed9d3a986c1fde771892c2e2e3287f29ceaa4f82d7b45bc9a9b944442"
ROSTER = PUBLIC / "reservation.json"
DATA = LOCAL / "parallel"
COUNT = 256


def prepare():
    previous = latest.verify(compact.PANEL)
    last, stats, history = latest.reconstruct()
    assert stats == previous["summary"] and history == previous["original"]
    assert last == read(latest.SOURCE / "rows.json")
    assert len(last) == previous["pairs"]
    pool, hits, blocked, first = prior.reconstruct()
    second = read(prior.SOURCE / "rows.json")
    forbidden = blocked | latest.vocabulary(first + second + last)
    fresh, counts = latest.choose(pool, hits, forbidden, COUNT)
    new = [d for d in fresh if d["corpus"] == "opus"]
    # Recheck the signed eligibility vectors and rank order in one separate pass.
    control = []
    seen = set(forbidden)
    for i in sorted(range(len(pool)), key=lambda x: pool[x]["rank"]):
        row = pool[i]
        names = latest.vocabulary((row,))
        if row["corpus"] != "opus" or any(hits[i]) or len(names) != 2 or names & seen:
            continue
        control.append(row)
        seen.update(names)
    assert control[:COUNT] == new
    assert len(control) == len(new) + counts["opus"]["surplus"]
    assert len(seen) == len(forbidden) + 2 * len(control)
    return new, dict(
        previous=len(first) + len(second) + len(last),
        admitted=len(control),
        selected=len(new),
        overlap=counts["opus"]["screened_out"],
        previous_or_duplicate=counts["opus"]["previous_or_duplicate"],
    )


def schedule():
    plans = compact.sched.stages()
    assert compact.sched.STAGES[:2] == ("all", "review")
    plan = compact.sched.merge(plans[:2])
    digest = sha256(plan.rows.tobytes())
    digest.update(plan.batch.tobytes())
    summary = plan.describe()
    pieces = [p.describe() for p in plans[:2]]
    assert pieces[0]["requests"] == 8396580
    for k, v in summary.items():
        assert v == sum(p[k] for p in pieces)
    return plan, dict(
        **summary, stages=pieces, order=digest.hexdigest(), stress=compact.src.stressful(plan)
    )


def approved(pin):
    if not __debug__ or sha(REGISTER) != PROTOCOL or sha(ROSTER) != pin:
        raise ValueError("Use the registered protocol and original source seal")
    doc = read(ROSTER)
    assert doc["code"] == sha(__file__) and doc["protocol"] == PROTOCOL
    assert doc["previous"] == compact.PANEL == sha(latest.PANEL)
    assert doc["assets"]["prompts"] == sha(DATA / "prompts.json")
    return doc


def prompts(pin):
    doc = approved(pin)
    x = read(DATA / "prompts.json")
    assert 2 * doc["selection"]["selected"] == len({r["id"] for r in x}) == len(x)
    assert all(set(v) == {"id", "tokens", "prompt"} for v in x)
    return x


def main():
    t = perf_counter()
    c = cpu()
    if not __debug__ or sha(REGISTER) != PROTOCOL or ROSTER.exists() or DATA.exists():
        raise ValueError("Preserve first registration")
    compact.source()
    _, original = compact.order()
    assert original == read(compact.PROBE)["design"]
    plan, summary = schedule()
    rows, n = prepare()
    questions, answers = base.materialize(rows)
    assert len(questions) == len(answers) == len(rows) * 2
    for k, (question, answer) in enumerate(zip(questions, answers, strict=True)):
        pair = rows[k // 2]
        assert pair["key"] == answer["key"] and answer["id"] == question["id"]
        assert pair[answer["direction"]] == answer["answer"]
    LOCAL.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=LOCAL) as folder:
        folder = Path(folder)
        sub = folder / "parallel"
        sub.mkdir()
        files = {}
        for tag, paper in dict(rows=rows, prompts=questions, answers=answers).items():
            path = sub / (tag + ".json")
            write(path, paper)
            files[tag] = sha(path)
        cost = receipt(c, t)
        assert not cost["swap_bytes"] and cost["seconds"] < 5400
        info = dict(
            protocol=PROTOCOL,
            code=sha(__file__),
            previous=compact.PANEL,
            original=original["ordered"],
            design=summary,
            selection=n,
            assets=files,
            qualified=len(rows) >= 224,
            cost=cost,
        )
        sub.rename(DATA)
        write(ROSTER, info)
    assert prompts(sha(ROSTER)) == questions
    print("terminal", len(plan.batch), n, sha(ROSTER), flush=True)


if __name__ == "__main__":
    main()
