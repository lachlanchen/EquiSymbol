"""Independent reconstruction of source roles, free replies, metrics and resampling."""

from __future__ import annotations

from collections import Counter
from math import fsum, floor
import sys
from time import perf_counter
from zipfile import ZipFile
import numpy as np

from radial.stream_actions import Alphabet
from radial.stream_folio import Folio
from radial.stream_exchange import loads
from radial.stream_partner import OPEN, CLOSE, START_IMAGE, END_IMAGE, PATCH, STOPS
from radial.stream_tape import Joint
from research import grade_stream_page_language as report
from research import check_stream_page_inputs as admission
from research import audit_stream_reading_transfer as other
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows

run = report.emitted
data = run.data
HERE = "research/recount_stream_page_language.py"
OUT = data.OUT / "verification.json"


def check_target(joint, raw, display, ans):
    alpha = joint.alphabet
    lengths = 0
    ids = []
    for j, (n, pin, kind) in enumerate(ans["strokes"]):
        part = Folio(raw.cells[lengths : lengths + n])
        assert len(part) == n and part.fingerprint == pin
        lengths += n
        if kind == "word":
            i = alpha.lookup[alpha.spelling.bytes(part)]
            assert n > 0 and alpha.action(i).fingerprint == pin
        else:
            assert kind in ("stop", "close") and n == 0 and j + 1 == len(ans["ids"])
            i = sorted(STOPS)[int(kind == "close")]
        ids.append(i)
    assert len(raw) == lengths and ids == ans["ids"]
    assert joint.code.recover(joint.code.pack(ids)).ids == tuple(ids)
    content = b"".join(alpha.words[i] for i in ids if i not in STOPS)
    assert alpha.spelling.bytes(display) == alpha.spelling.bytes(raw) == content
    expected = alpha.spelling.render(content)
    assert all(c.rgba == d.rgba for c, d in zip(expected.cells, display.cells, strict=True))
    text = content.decode(errors="replace")
    assert ans["valid_utf8"] == bool(content == text.encode()) and text == ans["text"]
    assert (ans["stop"] == "eos") == bool(ids[-1] in STOPS)
    return int(len(raw) != len(display))


def check_query(alpha, wire, req, case):
    assert wire.fingerprint == alpha.spelling.render(case["text"].encode()).fingerprint
    body = alpha.spelling.bytes(wire)
    assert body == case["text"].encode()
    controls = [OPEN, *alpha.encode("user\n")]
    im = req["images"]
    assert len(im) == int(case["image"] is not None)
    if im:
        v = im[0]
        assert v["positions"] == v["size"][0] * v["size"][1] // 1024 and v["valid_slots"] == 0
        controls.extend([START_IMAGE, *[PATCH] * v["positions"], END_IMAGE])
    ids = alpha.encode(body.decode())
    assert list(req["ids"]) == controls + [
        *ids,
        CLOSE,
        *alpha.encode("\n"),
        OPEN,
        *alpha.encode("assistant\n"),
    ]
    assert req["carriers"][1]["count"] == len(ids)
    assert not any(i in STOPS or i == OPEN for i in ids)


def physical(schedule, answers, release, preflight):
    t = perf_counter()
    m = read(admission.CARD)
    assert sha(admission.CARD) == preflight and m["inputs"] == run.PIN
    assert m["bindings"] == run.pins() and m["script"] == sha(admission.SRC)
    prepared = load_rows(admission.DIGEST, m["digest"])
    _, native = data.old.lexicon()
    joint = Joint(Alphabet.qwen(native.alphabet.spelling))
    count = Counter()
    calls = Counter()
    checked = Counter()
    with ZipFile(run.ROOT / "pixels.zip") as z:

        def ink(key):
            x = z.read(key)
            assert data.digest(x) == key
            return native.read(loads(x, native)).cells

        for i, (q, a, p) in enumerate(zip(schedule, answers, prepared, strict=True)):
            assert all(p[k] == a[k] for k in ("source", "key", "prompt"))
            k = run.group(q)
            assert a["measured"] == (calls[k] < run.REPLAY_PER_CLASS)
            calls[k] += 1
            if a["measured"]:
                checked[k] += len(a["ids"])
            query = ink(a["source"])
            check_query(joint.alphabet, query, a["prompt"], q)
            raw = ink(a["physical"])
            answer = ink(a["wire"])
            split = check_target(joint, raw, answer, a)
            count.update(
                rows=1,
                steps=len(a["ids"]),
                raw=len(raw),
                joined=len(answer),
                positions=len(query),
                requested=int(bool(q["image"])),
                different_lengths=split,
            )
            if (i + 1) % 500 == 0:
                print("pixels", i + 1, count["steps"], round(perf_counter() - t, 1), flush=True)
    assert count["rows"] == release["physical"] == m["outputs"]
    assert count["positions"] == m["positions"]["text"]
    assert count["steps"] == sum(r["steps"] for r in release["observed"]["classes"].values())
    assert checked == {k: r["steps"] for k, r in release["observed"]["comparisons"].items()}
    return dict(replay=dict(count), menu_comparisons=dict(checked), classes=dict(calls))


def ballot(roster, replies):
    _, old_articles, previous, earlier, _ = data.old.verify(data.TRANSFER)
    _, _, archive = data.flow.verify(data.PAGES)
    source = {r["id"]: r for r in old_articles}
    gold = other.keyset(old_articles)
    new = [{**q, "answer": q["key"], "lost": 0} for q in roster]
    allvotes = {}
    for requests, answers, family in (
        (new, replies, "new"),
        (previous, earlier, "native"),
        (archive["requests"], archive["replies"], "breaks"),
    ):
        by = {(e["task"], e["key"]): e for e in answers}
        for r in requests:
            name = r["arm"]
            if family == "breaks":
                if name not in {
                    "clean-camera-line",
                    "clean-learned-line",
                    "noisy-camera-line",
                    "noisy-learned-line",
                }:
                    continue
                name = "native-" + name[:-5]
            elif family == "native":
                if name not in ("typed", "field", "both", "swapped", "omitted"):
                    continue
                name = "native-" + name
            head, grade = other.ballot(r, by.get((r["task"], r["answer"])), source[r["id"]], gold)
            k = (r["id"], r["number"], name)
            assert k not in allvotes
            allvotes[k] = dict(head, arm=name, **grade)
    return allvotes


def difference(a, b, record):
    if isinstance(a, dict):
        assert set(a) == set(b), set(a) ^ set(b)
        for k, v in a.items():
            difference(v, b[k], record)
    elif isinstance(a, (float, np.floating)):
        drift = abs(a - b)
        assert drift < 1e-12, (a, b)
        record.append(float(drift))
    else:
        assert a == b, (a, b)


def interval(d):
    # Inverse-CDF percentile interpolation on paired resamples.
    z = np.array(d, dtype="float64")
    n = len(z)
    sample = np.random.Generator(np.random.PCG64(770808)).choice(z, (10000, n))
    y = sample.sum(axis=1) / n
    y.sort()

    def percentile(x):
        f = 9999 * x
        j = floor(f)
        return y[j] * (1 - (f - j)) + y[j + 1] * (f - j)

    return dict(
        n=n,
        difference=fsum(z) / n,
        lower=percentile(0.025),
        upper=percentile(0.975),
        gains=int(np.count_nonzero(z > 0)),
        losses=int(np.count_nonzero(z < 0)),
    )


def stats(allvotes, summary, errors):
    def mean(v):
        return fsum(v) / len(v)

    n = 0
    for label, s in summary.items():
        task, lang, *tag = label.split("/")
        read_task = task == "read"
        rows = [
            v
            for v in allvotes.values()
            if v["task"] == task and v["lang"] == lang and (not tag or [v["source"]] == tag)
        ]
        addresses = sorted({r["unit"] for r in rows})
        target = "exact" if read_task else "chrf"
        assert s["units"] == len(addresses)
        by = {}
        assert set(s["methods"]) == {v["arm"] for v in rows}
        for arm, item in s["methods"].items():
            block = sorted((r for r in rows if r["arm"] == arm), key=lambda x: (x["unit"], x["number"]))
            assert len(block) == len(addresses) * (1 + int(read_task))
            metrics = {
                k: sum(r[k] for r in block)
                for k in ["exact", "eos", "nonempty", "valid", "missing", "truncated"]
            }
            values = {"primary": []}
            if read_task:
                values = {"primary": [], "both": [], "f1": []}
                for i, unit in enumerate(addresses):
                    a, b = block[2 * i : 2 * i + 2]
                    assert a["unit"] == unit == b["unit"] and [a["number"], b["number"]] == [0, 1]
                    values["primary"].append((a[target] + b[target]) / 2)
                    values["both"].append(a[target] * b[target])
                    values["f1"].append((a["f1"] + b["f1"]) / 2)
                metrics.update(f1=mean(values["f1"]), both=sum(values["both"]))
            else:
                values["primary"] = [r[target] for r in block]
                metrics.update(chrf=mean(values["primary"]), donor=mean([r["donor"] for r in block]))
            metrics["n"] = len(block)
            difference(metrics, item, errors)
            by[arm] = values
        for key, kinds in s["compare"].items():
            a, b = key.split("/")
            assert set(kinds) == set(by[a])
            for kind, m in kinds.items():
                change = [v - w for v, w in zip(by[a][kind], by[b][kind], strict=True)]
                difference(interval(change), m, errors)
                n += 1
    return n


def main(freeze, pin, preflight):
    t = perf_counter()
    unit = cpu()
    assert not OUT.exists() and sha(report.PUB) == pin
    g = read(report.PUB)
    assert (
        g["freeze"] == freeze
        and g["script"] == sha(report.HERE)
        and g["seed"] == 770808
        and g["draws"] == 10000
    )
    release, cases, unique, answers = run.verified(freeze)
    assert data.prior() == cases
    m = physical(unique, answers, release, preflight)
    votes = ballot(cases, answers)
    errors = []
    seen = set()
    for x in load_rows(report.LOCAL, g["marks"]):
        k = (x["id"], x["number"], x["arm"])
        assert k not in seen
        difference(votes[k], x, errors)
        seen.add(k)
    assert len(votes) == len(seen) == g["n"]
    n = stats(votes, g["summary"], errors)

    def strict(k):
        return (
            min(g["summary"]["read/" + lang]["compare"][k]["primary"]["lower"] for lang in ["en", "zh"])
            > 0
        )

    a = strict("noisy-learned/native-noisy-learned")
    b = strict("noisy-learned/noisy-photo")
    assert g["decision"] == dict(
        beats_native=a, beats_photograph=b, combined=strict("noisy-combined/noisy-learned")
    )
    assert g["primary"] == (a and b)
    assert sha(report.PUB) == pin and sha(run.FREEZE) == freeze
    write(
        OUT,
        dict(
            source=sha(HERE),
            admission=preflight,
            freeze=freeze,
            result=pin,
            rows=len(votes),
            controls=sha("research/audit_stream_reading_transfer.py"),
            physical=m,
            contrasts=n,
            maximum=max(errors),
            values=len(errors),
            decision=g["decision"],
            cost=receipt(unit, t),
        ),
    )
    print(sha(OUT), m, len(votes), n, max(errors), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
