"""Check each ordered trace and each ink packet, then compare independent answers."""

from collections import Counter, defaultdict
from statistics import median
import sys
from zipfile import ZipFile

from research.visual_dialogue import responses
from . import study as s
from .study import c
from equisymbol.visual_dialogue import sightline_session as speech


def same(a, b):
    return (
        a.feedback == b.feedback
        and a.stop == b.stop
        and a.displayed.payload == b.displayed.payload
        and a.record() == b.record()
    )


def summarize(records, z, pages, *, byte_width):
    counts = Counter()
    times = defaultdict(list)
    resident = []
    saving = []
    prefixes = []
    seen = set()
    for i, (row, group) in enumerate(zip(records, pages, strict=True)):
        assert (
            row["i"] == i
            and row["rgb"] == group[0]["rgb"]
            and row["indices"] == [group[0]["index"], group[-1]["index"]]
        )
        turns = row["steps"]
        words = row["columns"]
        n = words * byte_width
        assert 0 < words <= 3072 and row["prefix_bytes"] == n
        times["control_prefill"].append(row["control_open_s"])
        times["scan"].append(row["scan_s"])
        prefixes.append(n)
        answers = {k: responses.replay(z, v, seen) for k, v in turns.items()}
        required = {"first", "last", "again", "first_control", "last_control"}
        if answers["first"].complete:
            required.add("why")
        assert set(turns) == required
        for name, v in turns.items():
            answers_here = answers[name]
            assert v["limit"] == (48 if name == "why" else 64)
            assert v["follow"] == (name == "why")
            counts["emissions"] += 1
            times[name].append(v["time_s"])
            if name.endswith("_control"):
                assert v["reused"] == words
                continue
            k = v["memory"]
            counts["checks"] += 1
            counts["checked_bytes"] += v["checked_bytes"]
            assert (
                v["checked_bytes"] == n
                and k["page"] == words
                and k["prefix_bytes"] == n
            )
            assert (
                v["reused"]
                == dict(
                    first=0,
                    why=turns["first"]["memory"]["branch"],
                    last=words,
                    again=words,
                )[name]
            )
            branch = v["positions"] + len(answers_here.feedback) - 1
            if not answers_here.complete or branch + 1 > speech.CAPACITY:
                branch = 0
            assert k["branch"] == branch and k["viewed"] == bool(branch)
            assert k["bytes"] == byte_width * (branch or words)
            assert k["additional_bytes_if_separate"] == (n if branch else 0)
            counts["shared_live_branches"] += int(bool(branch))
            resident.append(k["bytes"])
            if branch:
                saving.append(n)
        for a, b in (
            ("first", "first_control"),
            ("last", "last_control"),
            ("again", "first_control"),
        ):
            assert (
                turns[a]["positions"] == turns[b]["positions"]
                and turns[a]["grid"] == turns[b]["grid"]
            )
            counts["independent"] += 1
            counts["identical"] += int(same(answers[a], answers[b]))
            counts["stopped"] += int(answers[a].complete)
            counts["text_agreement"] += int(answers[a].text == answers[b].text)
        if "why" in answers:
            counts["follow_ups"] += 1
            counts["follow_stopped"] += int(answers["why"].complete)
    assert set(z.namelist()) == {h + ".eqg" for h in seen} and len(z.namelist()) == len(
        seen
    )

    def stats(xs):
        return (
            dict(min=min(xs), median=median(xs), max=max(xs), n=len(xs)) if xs else None
        )

    return dict(
        pages=len(pages),
        counts=dict(counts),
        unique_packets=len(seen),
        independent_parity=counts["independent"]
        == counts["identical"]
        == 3 * len(pages),
        timing={k: stats(xs) for k, xs in times.items()},
        memory=dict(
            resident=stats(resident),
            saved_when_active=stats(saving),
            pages=stats(prefixes),
        ),
    )


def main(pin):
    stamp, b = s.begin("verification")
    release, base = s.signed("run", pin)
    assert set(release["files"]) == {s.INK, s.DATA}
    items, _ = s.old.requests()
    pages = s.select(items)
    assert len(pages) == s.N == release["pages"]
    records = c.consume(s.OUTPUT / s.DATA, release["files"][s.DATA])
    with ZipFile(c.check(s.OUTPUT / s.INK, release["files"][s.INK])) as z:
        result = summarize(records, z, pages, byte_width=36 * 2 * 8 * 128 * 2)
    assert result["unique_packets"] == release["unique_packets"]
    binding = b | base | c.pins([s.R / "verify.py"])
    s.publish("verification", stamp, binding, **result)


if __name__ == "__main__":
    main(*sys.argv[1:])
