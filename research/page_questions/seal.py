"""Account for every cached slot and every original visual decision."""

from collections import Counter
from math import prod
from zipfile import ZipFile
import sys
from equisymbol.document_eye import conversation
from research.reading_conversation import emit as prior
from . import study as s, emit
from .study import c, first

ROWS = "readings.jsonl.gz"
FILES = (s.R / "seal.py", s.path("responses"), *emit.FILES)


def ledger(release):
    stories, path, others = first.panel()
    base = first.read("responses", release["baseline"])
    geo = release["geometry"]
    assert geo["fixed"] == geo["roles"] + geo["newline"] <= 32
    assert (geo["capacity"], geo["visual"], geo["reply"]) == (6144, 384, 64)
    out = []
    same = Counter()
    tallest = Counter()
    later, pressure, old_second = [], [], []
    decisions = 0
    with ZipFile(path) as originals:
        for i, story in enumerate(stories):
            donor = stories[others[i]]
            pages, queries = prior.task(originals, story, donor)
            with ZipFile(first.file(base, first.name(i))) as before, ZipFile(
                s.file(release, s.name(i))
            ) as bank:
                a = prior.record(before, story, donor, base["bindings"])["results"]
                b = emit.record(bank, story, donor, release["bindings"])["results"]
                names = {"data.json"}
                for arm in s.BRANCHES:
                    prev = None
                    first_row = None
                    for j, (_, h) in enumerate(queries):
                        key = f"{arm}/{j}"
                        card = b[key]
                        row = dict(i=i, mode=arm, turn=j, unavailable="failure" in card)
                        out.append(row)
                        if row["unavailable"]:
                            assert j > 0 and card["failure"] in (
                                "no_history",
                                "capacity",
                            )
                            assert (card["failure"] == "no_history") == (
                                not prev or not prev["ready"]
                            )
                            prev = None
                            continue
                        assert (
                            card["limit"] == 64 and card["system"] == release["model"]
                        )
                        assert card["follow"] == bool(j) and card["number"] == j + 1
                        assert (
                            card["route"] == "vision"
                            and card["page"]["rgb"] == pages[arm][1]
                        )
                        assert card["question"]["rgb"] == h and all(
                            card[x]["kind"] == "positioned"
                            for x in ("question", "page")
                        )
                        files = {f: key + "/" + f for f in conversation.CORE}
                        names.update(files.values())
                        actual = {k: bank.read(v) for k, v in files.items()}
                        n = conversation.replay(card, actual)
                        assert n == len(card["answer"]["feedback"]) <= 64
                        decisions += n
                        loc = card["storage"]
                        assert card["ready"] == (loc["branch"] > 0)
                        if card["ready"]:
                            assert (
                                card["answer"]["valid"]
                                and loc["branch"] == card["positions"] + n - 1
                            )
                        grids = card["grids"]
                        assert len(grids) == j + 2 and 308 <= prod(grids[-1]) <= 384
                        if not j:
                            first_row = card
                            assert (
                                card["reused"] == 0 and 2048 <= prod(grids[0]) <= 2560
                            )
                            identical = all(
                                a[key][k] == v
                                for k, v in card.items()
                                if k not in ("seconds", "timing")
                            )
                            if identical:
                                assert actual == {
                                    k: before.read(v) for k, v in files.items()
                                }
                            same[arm] += int(identical)
                            assert 2048 < card["positions"] <= 3072
                        else:
                            assert (
                                prev and prev["ready"] and prev["grids"] == grids[:-1]
                            )
                            assert (
                                card["reused"] == prev["storage"]["branch"]
                                and loc["page"] == first_row["storage"]["page"]
                            )
                            added = card["positions"] - card["reused"]
                            assert added == 1 + geo["fixed"] + prod(grids[-1])
                            later.append(added)
                        if arm == "intact" and j == 1:
                            old = a[key]
                            assert old["positions"] + 2048 > 6144
                            old_second.append(old["positions"] - old["reused"])
                        frontier = card["positions"] + n
                        assert (
                            frontier
                            <= 3072 + 64 + j * (geo["fixed"] + 384 + 64)
                            <= geo["upper_four"]
                            <= 6144
                        )
                        tallest[str(j + 1)] = max(tallest[str(j + 1)], frontier)
                        pressure.append(frontier)
                        row.update(
                            record=card["answer"],
                            reused=card["reused"],
                            continued=card["ready"],
                            files=card["sha256"],
                            visual=h,
                            source=pages[arm][1],
                            seconds=card["seconds"],
                            positions=card["positions"],
                            reserved=frontier,
                        )
                        prev = card
                assert (
                    len(bank.namelist()) == len(names) and set(bank.namelist()) == names
                )
    assert len(out) == 800 and release["sent"] == len(pressure)
    assert len({(r["i"], r["mode"], r["turn"]) for r in out}) == 800

    def histogram(rows):
        return dict(sorted(Counter(str(v) for v in rows).items()))

    def extent(xs):
        return [min(xs), max(xs)] if xs else None

    return (
        stories,
        out,
        dict(
            decisions=decisions,
            first_equal=dict(same),
            later_input=extent(later),
            old_second=extent(old_second),
            max_by_turn=dict(tallest),
            histogram=histogram(pressure),
            frontier=extent(pressure),
        ),
    )


def main(pin):
    t, b = s.begin("seal", *FILES)
    release = s.read("responses", pin)
    stories, rows, counts = ledger(release)
    files = {ROWS: c.rows(s.W / ROWS, rows)}
    assert s.rows(dict(files=files), ROWS) == rows and len(stories) == 100
    s.issue("seal", t, b, responses=pin, files=files, **counts)


def opened(pin):
    evidence = s.read("seal", pin)
    release = s.read("responses", evidence["responses"])
    stories, rows, counts = ledger(release)
    assert rows == s.rows(evidence, ROWS) and all(
        evidence[k] == v for k, v in counts.items()
    )
    return stories, rows, evidence


if __name__ == "__main__":
    main(*sys.argv[1:])
