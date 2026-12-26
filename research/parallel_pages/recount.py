"""Reprint the inputs, reread the delivered glyphs and re-pair by original article."""

from collections import Counter
from hashlib import sha256
import json
import math
import sys
from tempfile import TemporaryFile
import unicodedata
from zipfile import ZipFile

import numpy as np
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink, prompt, surface
from radial.ilm.tokens import lexicon
from research.ink_prediction import emit
from research.visual_dialogue import common as c, prepare, responses
from . import study as s, grade, project, seal, write


def sources(manifest, data, turns):
    truth = {}
    material = {}
    for lang, (path, digest) in s.SOURCES.items():
        assert sha256(path.read_bytes()).hexdigest() == digest
        for line in path.read_text().splitlines():
            r = json.loads(line)
            k = (sha256(r["link"].encode()).hexdigest(), lang, r["question_number"])
            assert k not in material and r["dialect"] == lang
            material[k] = r
    assert len(material) == 2700
    instructions = (
        "Reply with only the letter of the correct answer.",
        "请只写出正确答案的选项字母。",
        "請只寫出正確答案的選項字母。",
    )
    with TemporaryFile(dir=s.W) as fd:
        printer = prepare.Store(project.processor(), fd)

        def printed(txt, area):
            return printer.plane(ink.snapshot(prompt.drawable(txt)), area)

        pages = []
        blocks = manifest["roster"]
        assert len(blocks) == manifest["selected"] * 3
        for i, block in enumerate(blocks):
            assert block["numbers"] == [1, 2] and block["ordinal"] == i // 3
            row = material[block["article"], s.LANG[i % 3], 1]
            p = row["flores_passage"]
            assert p == material[block["article"], s.LANG[i % 3], 2]["flores_passage"]
            assert c.digest(p) == block["page_sha"]
            pages.append(printed(p, prompt.PAGE))
        schedule = []
        for j, source in enumerate(turns):
            k = j // 2
            lang = s.LANG[k % 3]
            number = j % 2 + 1
            block = blocks[k]
            row = material[block["article"], lang, number]
            rank = sha256(
                ("parallel-pages/1200473/" + row["link"]).encode()
            ).hexdigest()
            assert block["rank"] == rank
            assert (
                source["id"] == sha256(f"{rank}/{lang}/{number}".encode()).hexdigest()
            )
            assert source["lang"] == lang and source["number"] == number
            assert c.digest(row["question"]) == block["questions"][j % 2]
            options = [row["mc_answer" + str(index)] for index in range(1, 5)]
            assert list(map(c.digest, options)) == block["options"][j % 2]

            def screen(opts):
                return (
                    row["question"]
                    + "\n"
                    + "".join(f"{a}. {b}\n" for a, b in zip("ABCD", opts, strict=True))
                    + instructions[k % 3]
                )

            a = screen(options)
            p = printed(a, prompt.ASK)
            r = printed(screen(options[::-1]), prompt.ASK)
            for mode, images in (
                ("print", [pages[k], p]),
                ("reverse", [pages[k], r]),
                ("exchange", [pages[(k + 3) % len(pages)], p]),
                ("typed", [pages[k]]),
            ):
                parts = [None, a] if mode == "typed" else [None, None, prompt.DOUBLE]
                expected = printer.turn(parts, images)
                rec = source["variants"][mode]
                assert (
                    tuple(expected["ids"]) == tuple(rec["ids"])
                    and json.loads(json.dumps(expected["planes"])) == rec["planes"]
                )
                schedule.append(responses.Call(j, mode, 16, len(expected["ids"])))
            truth[j] = int(row["correct_answer_num"]) - 1
        fd.seek(0)
        h = sha256()
        for buf in iter(lambda: fd.read(1 << 20), b""):
            h.update(buf)
        assert h.hexdigest() == data["files"]["surfaces"]
    ordered = sorted(schedule, key=lambda item: item.n)
    seq = []
    for q in ordered:
        if not seq or len(seq[-1]) >= 8 or q.n > 4096 // (1 + len(seq[-1])):
            seq.append([])
        seq[-1].append(q)
    assert len(seq) == data["groups"] and responses.order(seq) == data["schedule"]
    return truth, seq


def recover(turns, seq, reading, ledger, truth):
    alphabet = surface.partner().joint.alphabet
    symbols = lexicon()
    calls = [(g, t.i, t.key, t.n) for g, group in enumerate(seq) for t in group]
    packed = {}
    for arm in s.ARMS:
        todo = iter(calls)
        for part in reading["reports"][arm]["parts"]:
            d = write.directory(arm, part["first"])
            with ZipFile(c.check(d / emit.PACKETS, part["files"][emit.PACKETS])) as z:
                for row in c.consume(d / emit.ITEMS, part["files"][emit.ITEMS]):
                    group, i, route, n = next(todo)
                    assert (row["group"], row["row"], row["view"], row["n"]) == (
                        group,
                        i,
                        route,
                        n,
                    )
                    assert row["id"] == turns[i]["id"] and row["limit"] == 16
                    response = row["record"]
                    b = z.read(row["packet"] + ".eqg")
                    assert sha256(b).hexdigest() == row["packet"]
                    copy = Carrier.receive(symbols, b)
                    assert not copy.corrections
                    try:
                        value = alphabet.spelling.bytes(copy.ink).decode("utf8")
                    except UnicodeDecodeError:
                        value = None
                    assert value == response["text"]
                    closed = response["boundaries"][-1][0] in ("close", "stop")
                    assert closed == (response["stop"] != "cap")
                    letter = unicodedata.normalize("NFKC", value or "").strip().upper()
                    yes = closed and letter in list("ABCD")
                    selected = (
                        ("DCBA" if route == "reverse" else "ABCD").index(letter)
                        if yes
                        else -1
                    )
                    rec = ledger[arm, i]
                    assert rec["id"] == row["id"] and rec["target"] == truth[i]
                    expected = rec["answers"][route]
                    assert expected == dict(
                        packet=row["packet"],
                        marks=row["marks"],
                        stop=response["stop"],
                        chosen=selected,
                        letter="ABCD".index(letter) if yes else -1,
                        closed=closed,
                        cap=not closed,
                        valid=yes,
                        correct=selected == truth[i],
                    )
                    assert (arm, i, route) not in packed
                    packed[arm, i, route] = (selected, closed)
        assert next(todo, None) is None
    assert len(packed) == len(ledger) * 4
    return packed


def assess(n, report, choices, truth):
    # Sum integer credits within a family before dividing. Weight the same
    # aligned families by their independently reconstructed bootstrap counts.
    draw = np.random.default_rng(1200473).choice(n, (10_000, n), replace=True)
    weights = np.stack([np.bincount(x, minlength=n) for x in draw])
    drift = 0.0
    intervals = 0

    def validate(local, denom, expect):
        nonlocal intervals, drift
        obs = np.array(local, dtype=np.int64)
        L, H = np.quantile((weights @ obs) / (denom * n), [0.025, 0.975])
        for val, key in (
            (L, "lower"),
            (H, "upper"),
            (sum(local) / (n * denom), "estimate"),
        ):
            err = abs(float(val) - expect[key])
            assert math.isfinite(err) and err < 1e-12
            drift = max(drift, err)
        intervals += 1

    names = (*s.LANG, "equal_language")
    groups = {}
    for arm in s.ARMS:
        overall = report["arms"][arm]
        for k, name in enumerate(names):
            use = [j for j in range(6 * n) if k == 3 or j // 2 % 3 == k]
            counts = overall["languages"][name]

            def hit(j, mode):
                return choices[arm, j, mode][0] == truth[j]

            def pair(j):
                return hit(j, "print") and hit(j, "reverse")

            for route in s.ROUTES:
                num = Counter()
                for j in use:
                    code, closed = choices[arm, j, route]
                    num.update(
                        questions=1,
                        closed=int(closed),
                        cap=int(not closed),
                        valid=int(code >= 0),
                        correct=int(code == truth[j]),
                        invalid_closed=int(closed and code < 0),
                        unscorable_as_letters=int(code < 0),
                    )
                assert dict(num) == counts["views"][route]
            valid = [
                j
                for j in use
                if min(choices[arm, j, r][0] for r in ("print", "reverse")) >= 0
            ]
            assert counts["comparable"] == len(valid)
            assert counts["discordant"] == sum(
                choices[arm, j, "print"][0] != choices[arm, j, "reverse"][0]
                for j in valid
            )
            assert counts["pages"] == len(use) // 2
            for metric in ("both_orders", "whole_page", "typed", "exchange", "print"):
                if metric == "whole_page":
                    obs = [int(pair(j) and pair(j + 1)) for j in use[::2]]
                    assert sum(obs) == counts["whole"]
                elif metric == "both_orders":
                    obs = [int(pair(j)) for j in use]
                    assert sum(obs) == counts["both"]
                else:
                    obs = [int(hit(j, metric)) for j in use]
                groups[arm + "." + metric, name] = np.array(obs)
                validate(
                    np.array(obs).reshape(n, -1).sum(1),
                    len(obs) // n,
                    counts["rates"][metric],
                )
            if k == 3:
                assert overall["all_twelve"] == sum(
                    all(pair(i + j) for j in range(6)) for i in range(0, n * 6, 6)
                )
    for slug, variants in report["contrasts"].items():
        a, b = slug.split("-")
        for name in names:
            delta = groups[a, name] - groups[b, name]
            rec = variants[name]
            assert (
                rec["gains"] == sum(delta > 0)
                and rec["losses"] == sum(delta < 0)
                and rec["ties"] == sum(delta == 0)
            )
            validate(delta.reshape(n, -1).sum(1), len(delta) // n, rec)
    limits = {
        "plane.both_orders-original.both_orders": 0.0,
        "plane.both_orders-ink.both_orders": -0.03,
        "plane.print-plane.exchange": 0.0,
    }
    passed = {
        k: report["contrasts"][k][names[-1]]["lower"] > v for k, v in limits.items()
    }
    assert (
        report["thresholds"] == limits
        and passed == report["passed"]
        and report["joint"] == all(passed.values())
    )
    assert intervals == 96
    return dict(
        intervals=intervals,
        maximum_difference=drift,
        questions=len(truth),
        packets=len(choices),
    )


def main(pin):
    t = s.begin("recount")
    b = s.read("result", pin)
    fixed = s.read("sealed", b["sealed"])
    reading, data = seal.closed(fixed["write"])
    cohort = s.read("selection", data["selection"])
    with project.Cache(data) as cache:
        truth, seq = sources(cohort, data, cache.turns)
        ledger = {(r["arm"], r["row"]): r for r in c.consume(grade.ROWS, b["private"])}
        assert len(ledger) == 18 * b["articles"]
        decoded = recover(cache.turns, seq, reading, ledger, truth)
    verification = assess(b["articles"], b, decoded, truth)
    bindings = b["bindings"] | s.bind(s.R / "recount.py", s.path("result"))
    s.publish(
        "recount",
        t,
        bindings,
        result=pin,
        verification=verification,
        passed=True,
        method="Reprinted visual inputs, compared compressed tensors, regrouped schedules and decoded every displayed packet. Shared compositor, processor and glyph interpreter.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
