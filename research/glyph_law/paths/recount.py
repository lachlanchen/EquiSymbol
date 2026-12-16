"""Independent pixel-to-name replay, scalar chrF and count-weighted paired intervals."""

from collections import Counter
from math import fsum
from time import perf_counter
import sys

import numpy as np
from safetensors.numpy import load_file

from research import recount_ilm_external as alternate
from research.glyph_law.paths import score, emit as e
from research.glyph_law.translations import redraw, targets
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write

DEST = e.PUBLIC / "recount.json"
NAMES = ("one", "two", "four")
ALL = NAMES + ("shared", "assistant")
SEED = 8125902


def physical(rows, queries, cards):
    alphabet = e.external.tokens.lexicon()
    reader = redraw.FeedbackPen().readout
    e.src.atlas.open_seal(e.src.BANK)
    reverse = load_file(e.src.atlas.TABLE)["unambiguous"]
    atlas = {
        tile.tobytes(): ("\ufffc" if idx < 0 else chr(idx))
        for tile, idx in zip(e.src.pictures().numpy(), reverse, strict=True)
    }
    stats = Counter()
    replies = [load_rows(e.files(k)[1], cards[k]["file"]) for k in (1, 2, 4)]
    for q, row, *raw in zip(queries, rows, *replies, strict=True):
        page = e.external.page(q).page
        for key, r in zip(NAMES, raw, strict=True):
            assert q["id"] == row["id"] == r["id"]
            answers = row["outputs"]
            item = e.record.read(page, r["reply"])
            assert item.cells.fingerprint == answers[key]["ink"]
            printed = redraw.native.interpret(item, reader, known=alphabet.known)
            letters = []
            unique = []
            valid = True
            for event in item.decisions.events:
                if event.verb == e.record.DRAW:
                    cell = item.cells.cells[len(letters)]
                    assert e.record.read_bytes(cell) == event.ink
                    unique.append(atlas[event.ink])
                    letters.append(printed.names[len(letters)])
                    stats["draws"] += 1
                elif event.verb == e.record.LIFT:
                    for j in range(event.begin, event.end + 1):
                        cell = item.cells.cells[len(letters)]
                        assert cell == page.positions[j]
                        value = alphabet.known(cell) or "\ufffc"
                        unique.append(value)
                        letters.append(value)
                        stats["lifted"] += 1
                elif event.verb != e.record.HALT:
                    valid = False
            assert len(letters) == len(unique) == len(item.cells)
            stop = "control" if not valid else "eos" if item.stop == "eos" else "cap"
            for name, txt in ((key, letters), (key + "_inverse", unique)):
                expected = answers[name]["answer"]
                assert expected["id"] == q["id"] and expected["lost"] == 0
                assert (
                    expected["text"] == "".join(txt).strip()
                    and expected["valid"] == valid
                    and expected["stop"] == stop
                )
            stats["programs"] += 1
    return dict(stats)


def scores(rows, truth):
    assert len(rows) == len(truth) == 2048
    count = 0
    for i, (row, t) in enumerate(zip(rows, truth, strict=True)):
        donor = truth[i // 1024 * 1024 + (i + 2) % 1024]
        assert (row["id"], row["key"], row["donor"]) == (t["id"], t["key"], donor["id"])
        assert row["corpus"] == t["corpus"] == donor["corpus"]
        assert row["direction"] == t["direction"] == donor["direction"]
        for value in row["outputs"].values():
            actual = alternate.check_truth(value["answer"], t["answer"], donor["answer"])
            alternate.compare(value["grades"], actual)
            count += 1
    return count


def recount(rows, report, n=512, trials=10000):
    streams = {}
    rng = np.random.Generator(np.random.PCG64(SEED))
    columns = ALL + tuple(a + "_mismatch" for a in NAMES) + tuple(a + "_inverse" for a in NAMES)
    samples = []
    points = []
    different = 0.0
    n_tests = 0
    for j, corpus in enumerate(("opus", "flores")):
        ids = rng.integers(0, n, (trials, n))
        weights = np.zeros((trials, n))
        np.add.at(weights, (np.arange(trials)[:, None], ids), 1)
        assert np.all(weights.sum(-1) == n)
        group = []
        for offset, lang in enumerate(("en", "zh")):
            tag = corpus + "_" + lang
            x = rows[2 * j * n + offset : 2 * (j + 1) * n : 2]
            assert len(x) == n and all(r["corpus"] == corpus and r["direction"] == lang for r in x)
            measured = report["groups"][tag]
            for name in (*ALL, *(a + "_inverse" for a in NAMES)):
                obs = measured["observed"]["arms"][name]
                tally = Counter()
                for r in x:
                    tally.update(r["outputs"][name].get("events", {}))
                assert dict(tally) == obs["events"]
                for key, num in obs["scores"].items():
                    total = fsum(r["outputs"][name]["grades"][key] for r in x)
                    alternate.compare(
                        float(num),
                        total / n
                        if key in ("chrf", "wrong", "delta", "ended_chrf", "ended_wrong")
                        else total,
                    )

            def get(r, col):
                key = col.removesuffix("_mismatch")
                metric = "ended_wrong" if col != key else "ended_chrf"
                return r["outputs"][key]["grades"][metric]

            matrix = np.array([[get(r, name) for name in columns] for r in x])
            draw = weights @ matrix / n
            streams[tag] = (matrix, draw)
            samples.append(draw)
            group.append(matrix)
        points.append((group[0] + group[1]) / 2)
    streams["macro"] = (np.concatenate(points), sum(samples) / 4)
    for tag, (values, resampled) in streams.items():
        doc = report["macro"] if tag == "macro" else report["groups"][tag]
        for i, name in enumerate(columns):
            alternate.compare(float(doc["scores"][name]), fsum(values[:, i]) / len(values))
        assert len(doc["differences"]) == 15
        for contrast, effect in doc["differences"].items():
            a, b = map(columns.index, contrast.split("_minus_"))
            gaps = values[:, a] - values[:, b]
            assert [effect[k] for k in ("wins", "ties", "losses")] == [
                int((gaps > 0).sum()),
                int((gaps == 0).sum()),
                int((gaps < 0).sum()),
            ]
            lower, upper = np.percentile(resampled[:, a] - resampled[:, b], [2.5, 97.5])
            different = max(
                different,
                abs(float(lower) - effect["lo"]),
                abs(float(upper) - effect["hi"]),
                abs(fsum(gaps) / len(gaps) - effect["mean"]),
            )
            n_tests += 1
    assert different < 1e-12
    result = report["macro"]["differences"]
    passed = all(result["four_minus_" + a]["lo"] > 0 for a in ("one", "shared"))
    text = True
    for group in report["groups"].values():
        tests = group["differences"]
        passed = (
            passed
            and group["observed"]["arms"]["four"]["scores"]["ended"] / n >= 0.9
            and tests["four_minus_one"]["mean"] >= -0.02
            and tests["four_minus_four_mismatch"]["lo"] > 0
        )
        text = text and tests["four_minus_assistant"]["lo"] > -0.02
    assert passed == report["decision"]["passed"] and text == report["decision"]["text_parity"]
    return dict(intervals=n_tests, max_drift=different)


def main(pin):
    start = perf_counter()
    cg = e.src.bounds(8, False)
    if DEST.exists() or not pin or sha(score.RESULT) != pin:
        raise ValueError("Supply original signed result")
    report = read(score.RESULT)
    assert report["code"] == sha(score.__file__) and report["seed"] == SEED and report["trials"] == 10000
    queries, cards, _, _ = score.qualify(report["source"], report["replay"], report["prior"])
    rows = list(load_rows(score.LEDGER, report["file"]))
    counts = physical(rows, queries, cards)
    grades = scores(rows, targets(queries))
    detail = recount(rows, report)
    used = e.src.receipt(cg, start)
    assert used["seconds"] < 5400 and not used["swap_bytes"]
    write(
        DEST,
        dict(
            result=pin,
            program=sha(__file__),
            similarity=sha(alternate.__file__),
            physical=counts,
            grades=grades,
            **detail,
            cost=used,
        ),
    )
    print("terminal", sha(DEST), grades, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
