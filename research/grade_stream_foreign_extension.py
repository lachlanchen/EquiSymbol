"""Join the unmodified first slice and the disjoint extension back to the 49-class panel."""

from __future__ import annotations
import sys
import time
import resource
from collections import defaultdict, Counter
from radial.stream_folio import Folio
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research import stream_foreign_extension as bound
from research import grade_stream_foreign as original
from research.grade_stream_interleaved import contrast

RECEIPT = bound.PUBLIC / "result.json"
LEDGER = bound.FOLDER / "joined.jsonl.gz"
SYSTEMS = (*bound.original.CONDITIONS, "native", "native_handles", "native_hidden", "nearest")


def summarise(rows):
    table = {}
    for name in SYSTEMS:
        right = Counter()
        variants = defaultdict(dict)
        for r in rows:
            a = r["scores"][name]
            k = r["variant"]
            right[k] += int(a["hit"])
            variants[r["group"]][k] = a
        answers = list(variants.values())
        table[name] = dict(
            correct=right,
            by_language={
                language: sum(
                    r["scores"][name]["hit"]
                    for r in rows
                    if r["lang"] == language and r["variant"] == "different"
                )
                for language in ["en", "zh"]
            },
            both=sum(r["different"]["hit"] and r["exchange"]["hit"] for r in answers),
            changed=sum(r["different"]["surface"] != r["exchange"]["surface"] for r in answers),
            old_on_exchange=sum(r["exchange"]["old"] for r in answers),
            stopped=sum(r["scores"][name]["ending"] for r in rows),
        )
    cases = [r for r in rows if r["variant"] == "different"]
    paired = {
        n: contrast(
            [r["cluster"] for r in cases],
            [int(r["scores"]["direct"]["hit"]) - int(r["scores"][n]["hit"]) for r in cases],
        )
        for n in SYSTEMS
        if n != "direct"
    }
    swapped = {r["group"]: r["scores"]["direct"]["old"] for r in rows if r["variant"] == "exchange"}
    paired["old_on_change"] = contrast(
        [r["cluster"] for r in cases],
        [int(r["scores"]["direct"]["hit"]) - int(swapped[r["group"]]) for r in cases],
    )
    supported = all(paired[n]["interval"][0] > 0 for n in ("handles", "native", "old_on_change"))
    return dict(units=len(cases), performance=table, comparisons=paired, advantage=supported)


def score(seal, initial, native):
    start = time.perf_counter()
    if (
        RECEIPT.exists()
        or sha(bound.FREEZE) != seal
        or sha(original.RESULT) != initial
        or sha(original.SMALL_RESULT) != native
    ):
        raise ValueError("expected final public hashes")
    h = read(bound.FREEZE)
    if bound.validate(*(h[k] for k in ["cohort", "first", "direct", "handles"])) != h:
        raise ValueError("unverified extension")
    prev, config, panel, indices = original.auth(h["first"])
    first = read(original.RESULT)
    if first["frozen"] != h["first"] or first["native"] != native:
        raise ValueError("mismatched primary releases")
    _, _, roster = bound.sources(h["cohort"])
    old, new = bound.split(load_rows(bound.KEY, panel["private"]), indices)
    if roster != dict(reuse=old, extend=new):
        raise ValueError("membership")
    selected = sorted(old + new)
    wanted = set(selected)
    glyphs, rows = original.raw_input(panel, selected)
    bank, partner = original.lexicons()
    verification = {}
    for name in bound.original.CONDITIONS:
        a = [r for r in load_rows(bound.original.file(name), prev["files"][name]) if r["id"] in wanted]
        b = list(load_rows(bound.outfile(name), h["files"][name]))
        if [r["id"] for r in a] != old or [r["id"] for r in b] != new:
            raise ValueError("membership drift")
        replies = sorted(a + b, key=lambda k: k["id"])
        prompts = original.make_requests(bank, partner, rows, name == "handles")
        values = {}
        for row, q, s in zip(rows, prompts, replies, strict=True):
            pictures = Folio(tuple(glyphs[k] for k in row["objects"]))
            values[row["id"]] = original.reconstruct(name, row, pictures, s, q, bank, partner)
        verification[name] = values
        print(name, len(values), time.perf_counter() - start, flush=True)
    known = {r["id"]: r for r in load_rows(original.ROWS, first["rows"]) if r["id"] in wanted}
    native_cases = {
        r["id"]: r
        for r in load_rows(original.SMALL_ROWS, read(original.SMALL_RESULT)["rows"])
        if r["id"] in wanted
    }
    nn = read(original.SMALL_RESULT)
    if nn["predictions"] != config["native"]:
        raise ValueError("different native model")
    from research.grade_stream_interleaved import keyed, NEAREST

    shots = {
        r["id"]: r
        for r in load_rows(NEAREST, keyed(config["native"])[0]["nearest"])
        if r["id"] in wanted
    }
    keys = {r["id"]: r for r in load_rows(bound.KEY, panel["private"]) if r["id"] in wanted}
    first_expected = {v["group"]: v["expected"] for v in keys.values() if v["variant"] == "different"}
    joined = []
    for r in rows:
        i = r["id"]
        t = keys[i]
        m = native_cases[i]
        if m["objects"] != r["objects"] or m["target"] != t["expected"] or len(t["objects"]) != 1:
            raise ValueError("pixel identity")
        obs = {name: q[i] for name, q in verification.items()}
        for a, b in [("native", "visual"), ("native_handles", "handles"), ("native_hidden", "hidden")]:
            obs[a] = m["scores"][b]
        value = shots[i]["object"]
        obs["nearest"] = dict(surface=Folio((glyphs[value],)).fingerprint, stop="eos", bytes_ok=True)
        outcomes = {}
        for method, a in obs.items():
            stopped = a["stop"] == "eos" and a["bytes_ok"]
            ok = stopped and a["surface"] == t["expected"]
            if method == "nearest" and ok != m["nearest"]:
                raise ValueError("nearest reconstruction")
            if method != "nearest" and i in known:
                earlier = known[i]["scores"][method]
                if (
                    earlier["whole"] != ok
                    or earlier["surface"] != a["surface"]
                    or earlier["ids"] != a["ids"]
                ):
                    raise ValueError("mismatch with existing ledger")
            outcomes[method] = dict(
                ending=stopped,
                hit=ok,
                surface=a["surface"],
                old=stopped and a["surface"] == first_expected[t["group"]],
            )
        joined.append(
            dict(
                id=i,
                lang=t["language"],
                variant=t["variant"],
                cluster=t["cluster"],
                group=t["group"],
                reused=i in known,
                scores=outcomes,
            )
        )
    if len(joined) != 3920:
        raise ValueError("complete correspondence")
    summary = summarise(joined)
    write(
        RECEIPT,
        dict(
            freeze=seal,
            first=initial,
            native=native,
            ledger=save_rows(LEDGER, joined),
            program=sha(__file__),
            new=summarise([r for r in joined if not r["reused"]]),
            full=summary,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            seconds=time.perf_counter() - start,
        ),
    )
    print("verified", sha(RECEIPT), summary["advantage"], summary["comparisons"]["native"])


if __name__ == "__main__":
    score(*sys.argv[1:])
