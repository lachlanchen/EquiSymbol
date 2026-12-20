"""Hold the picture, heading and edited page fixed across the three writers."""

from types import SimpleNamespace
from equisymbol.visual_dialogue import columns, letterpress as lp, library
from research.visual_dialogue import device, responses, common as c
from research.visual_library import ledger
from research.inline_glyphs import traces, rollout
from . import choose as d, prepare


ARMS = ("split", *prepare.ARMS)
VIEWS = ("actual", "supplied", "rotated", "absent")
HEAD = "head"
FILES = traces.FILES
HOME = d.W / "outputs"


def locations(arm):
    if arm not in (HEAD, *ARMS):
        raise ValueError("Unknown arm")
    return d.E / ("output_" + arm + ".json"), HOME / arm


def tables(book, r, titles):
    given = traces.supplied(book, r)
    table = given.rotated()
    assert ledger.summary(table)["rgb"] == r["rotated"]
    removed = {int(k): d.withdraw(given, int(k)) for k in r["missing"]}
    for a, m in removed.items():
        assert ledger.summary(m)["rgb"] == r["missing"][str(a)]
    reads, statuses = zip(*(library.read_page(book, q) for q in titles), strict=True)
    actual = [None if t is None else ledger.summary(t) for t in reads]
    same = [v == ledger.summary(given) for v in actual]
    result = dict(
        actual=reads,
        supplied=[given] * 6,
        rotated=[table] * 6,
        absent=[removed[k] for k in r["removed"]],
    )
    assert set(result) == set(VIEWS) and len(same) == len(result["absent"]) == 6
    return result, statuses, same


def runners(proc, trunk, writer, asks, pages):
    if not isinstance(writer, lp.Writer):
        return rollout.jobs(trunk, proc, writer, asks, pages)
    store = {}
    pending = []
    out = [None] * len(asks)
    for i, (ask, page) in enumerate(zip(asks, pages, strict=True)):
        if page is None:
            continue
        if id(page) not in store:
            store[id(page)] = (library.photograph(proc, page), lp.Tray.print(page))
        pending.append((i, (ask, *store[id(page)])))
    for offset in range(0, len(pending), 3):
        batch = pending[offset : offset + 3]
        for (i, _), answer in zip(
            batch, lp.generate(trunk, proc, writer, [q for _, q in batch]), strict=True
        ):
            out[i] = answer
    return out


def record(reply, table):
    pieces = reply.inspect(lp.Tray.print(table))
    if not 1 <= len(reply.actions) <= columns.MAX_ROWS or not (
        reply.stop == "stop"
        or (reply.stop == "cap" and len(reply.actions) == columns.MAX_ROWS)
    ):
        raise ValueError("Invalid termination")
    return dict(
        parts=pieces,
        scores=reply.scores,
        actions=reply.actions,
        lengths=reply.lengths,
        stop=reply.stop,
        valid=reply.stop == "stop"
        and all(p.get("text", "") is not None for p in pieces),
    )


def archive(z, seen, reply, table):
    if not isinstance(reply, lp.Reply):
        return traces.archive(z, seen, reply)
    item = SimpleNamespace(
        raw=reply.packet.ink,
        displayed=reply.packet,
        record=lambda: record(reply, table),
    )
    return responses.archive(z, seen, item)


def replay(z, seen, arm, claim, table):
    if arm == "split":
        return traces.replay(z, seen, claim, table)
    h = claim["packet"]
    raw = z.read(h + ".eqg")
    packet = lp.Carrier.receive(lp.lexicon(), raw)
    assert c.digest(raw) == h == claim["marks"] and not packet.corrections
    seen.add(h)
    r = claim["record"]
    actions = tuple((a, b) for a, b in r["actions"])
    scores = tuple((tuple(z), g) for z, g in r["scores"])
    reply = lp.Reply(packet, actions, tuple(r["lengths"]), r["stop"], scores)
    if c.orjson.dumps(
        record(reply, table), option=c.orjson.OPT_SORT_KEYS
    ) != c.orjson.dumps(r, option=c.orjson.OPT_SORT_KEYS):
        raise ValueError("Run, decision or reading mismatch")
    return reply


def write(book, proc, trunk, writer, r, z, seen, counts, titles):
    start = device.tick()
    asks = rollout.pictures(proc, r)
    pages, status, same = tables(book, r, titles)
    now = device.tick()
    time = dict(rank=r["rank"], inputs_s=now - start)
    answers = {}
    for view in VIEWS:
        tasks = [
            None if view == "supplied" and share else page
            for page, share in zip(pages[view], same, strict=True)
        ]
        answers[view] = runners(proc, trunk, writer, asks, tasks)
        finish = device.tick()
        time[view + "_s"] = finish - now
        now = finish
    turns = []
    for j, q in enumerate(r["questions"]):
        choices = {}
        for v in VIEWS:
            page = pages[v][j]
            if page is None:
                assert v == "actual"
                choices[v] = None
                continue
            counts[v] += 1
            if v == "supplied" and same[j]:
                choices[v] = choices["actual"]
            else:
                choices[v] = dict(
                    input=ledger.summary(page),
                    answer=archive(z, seen, answers[v][j], page),
                )
        turns.append(
            dict(
                question=q["question"], status=status[j], shared=same[j], views=choices
            )
        )
        counts["requests"] += 1
        counts["shared"] += int(same[j])
    time["archive_s"] = device.tick() - now
    return dict(source=traces.identity(r), turns=turns), time
