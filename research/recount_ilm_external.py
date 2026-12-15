"""Second pass over accepted source identities, physical decisions and sentence scores."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import math
import re
import sys
import unicodedata

import numpy as np
import torch

from research import score_ilm_external as assess
from research.stream_legend import sha, read, write

gen = assess.gen
data = gen.registry
OUT = data.PUBLIC / "verification.json"
LANGS = ("en", "zh")
CORPORA = ("opus", "flores")


def historical():
    # Reconstruct the order and membership from publisher release pointers and
    # positive-match witnesses. No inference and no second scan of the corpus.
    invite = read(data.MANIFEST)
    omitted, pins = data.avoid()
    assert invite["bindings"] == data.bindings(pins)
    blocked = set(omitted)
    raw = data.raw()
    saved = read(data.LOCAL / "proof.json")
    pool, _ = data.candidates(blocked, raw)
    hit = set()
    for keys in saved["witnesses"].values():
        hit.update(int(j) for j in keys if int(j) < 2 * len(pool))
    assert hit == set(np.flatnonzero(np.array(saved["hits"], dtype=bool).ravel()))

    def normalize(x):
        return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", x).casefold())

    def hash_of(x):
        return sha256(x.encode()).hexdigest()

    accepted = {}
    for lang in CORPORA:
        eligible = []
        for i, p in enumerate(pool):
            if p["corpus"] != lang:
                continue
            j = p["index"]
            en, zh = raw[lang][j]
            key = hash_of(f"parallel-v1/{lang}/{j}/{en}/{zh}")
            rank = hash_of("print-transfer/604230/" + key)
            assert (key, rank, en, zh) == (p["key"], p["rank"], p["en"], p["zh"])
            if hit.isdisjoint((2 * i, 2 * i + 1)):
                eligible.append((rank, key, en, zh))
        k = 0
        for rank, key, en, zh in sorted(eligible):
            a, b = map(normalize, (en, zh))
            if not a or not b or a == b or a in blocked or b in blocked:
                continue
            blocked.update((a, b))
            k += 1
            accepted[key] = (lang, en, zh)
            if k == 128:
                break
        assert k == invite["selection"][lang].get("selected", 0)
    assert list(accepted) == [p["key"] for p in read(data.LOCAL / "origins.json")]
    return accepted, len(hit)


def similarity(s, t):
    # Character orders up to the registered reference length, case-insensitive.
    a, b = [" ".join(x.casefold().split()) for x in (s, t)]
    terms = []
    for width in range(1, min(6, len(b)) + 1):
        count = Counter()
        for i in range(width, len(b) + 1):
            count[b[i - width : i]] += 1
        both = 0
        for i in range(width, len(a) + 1):
            g = a[i - width : i]
            if count[g]:
                count[g] -= 1
                both += 1
        terms.append((5 * both) / (max(0, len(a) - width + 1) + 4 * (len(b) - width + 1)))
    return math.fsum(terms) / max(len(terms), 1)


def check_truth(z, t, u):
    s = z["text"]
    end = z["stop"] == "eos"
    v = z["valid"]
    stop = end and v
    a, b = similarity(s, t), similarity(s, u)
    return dict(
        valid=int(v),
        eos=int(end),
        ended=int(stop),
        truncated=int(z["lost"] > 0),
        nonempty=int(bool(s)),
        exact=int(stop and s == t.strip()),
        cap=int(z["stop"] == "cap"),
        control=int(z["stop"] == "control"),
        chrf=a,
        ended_chrf=a if stop else 0.0,
        wrong=b,
        ended_wrong=b if stop else 0.0,
        delta=a - b,
    )


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k, v in a.items():
            compare(v, b[k])
    elif isinstance(a, float):
        assert math.isclose(a, b, abs_tol=1e-13, rel_tol=1e-12)
    else:
        assert a == b


def replay(prompts, ledger, codec, pen):
    marks = gen.tokens.lexicon()
    streams = [gen.load_rows(gen.raw(k), read(gen.release(k))["file"]) for k in gen.ARMS]
    raw_count = 0
    for i, (q, row, *r) in enumerate(zip(prompts, ledger, *streams, strict=True)):
        assert row["id"] == q["id"] and all(x["id"] == row["id"] for x in r)
        out = row["outputs"]
        page = gen.page(q).page
        for arm, x in zip(gen.ARMS, r, strict=True):
            raw_count += 1
            a = x["reply"]
            if arm == "assistant":
                ids = a["ids"] if a["stop"] == "cap" else a["ids"][:-1]
                try:
                    answer = codec.decode(ids).strip()
                    valid = True
                except UnicodeError:
                    answer = ""
                    valid = False
                assert valid == a["valid_utf8"]
                assert out[arm]["answer"] == dict(
                    id=q["id"], valid=valid, text=answer, stop=a["stop"], lost=0
                )
                continue
            ans = gen.record.read(page, a)
            assert out[arm]["ink"] == ans.cells.fingerprint
            names = gen.redraw.native.interpret(ans, pen.readout, known=marks.known)
            idx = 0
            unambiguous = []
            learned = []
            for event in ans.decisions.events:
                if event.verb == gen.record.LIFT:
                    for j in range(event.begin, event.end + 1):
                        cell = ans.cells.cells[idx]
                        assert page.positions[j] == cell
                        idx += 1
                        v = marks.known(cell) or "\ufffc"
                        learned.append(v)
                        unambiguous.append(v)
                elif event.verb == gen.record.DRAW:
                    assert event.ink == gen.record.read_bytes(ans.cells.cells[idx])
                    learned.append(names.names[idx])
                    unambiguous.append(pen.exact.get(event.ink) or "\ufffc")
                    idx += 1
            assert idx == len(ans.cells)
            for k, letters in ((arm, learned), (arm + "_exact_inverse", unambiguous)):
                z = out[k]["answer"]
                assert "".join(letters).strip() == z["text"] and z["id"] == q["id"]
                valid = all(not isinstance(part, int) for part in ans.parts)
                expected = (
                    "control" if not valid else "cap" if ans.stop in {"limit", "width"} else ans.stop
                )
                assert z["valid"] == valid and z["stop"] == expected and z["lost"] == 0
    return raw_count


def verify(ledger, refs, observed):
    decision = dict(transfer=True, replacement=True)
    rows = {r["id"]: r for r in ledger}
    details = {}
    for tag in CORPORA:
        for lang in LANGS:
            key = tag + "_" + lang
            block = [x for x in refs if x["corpus"] == tag and x["direction"] == lang]
            report = observed["groups"][key]
            n = report["n"]
            assert len(block) == n
            cells = []
            for j, x in enumerate(block):
                tx = rows[x["id"]]
                other = block[(j + 1) % n]
                assert tx["other"] == other["id"]
                scores = {}
                for arm, out in tx["outputs"].items():
                    scores[arm] = check_truth(out["answer"], x["answer"], other["answer"])
                    compare(scores[arm], out["grades"])
                cells.append(scores)
            for arm in cells[0]:
                counts = {}
                for metric in cells[0][arm]:
                    v = [a[arm][metric] for a in cells]
                    counts[metric] = math.fsum(v) / n if isinstance(v[0], float) else sum(v)
                compare(counts, report["scores"][arm])
            d = np.zeros((n, 3))
            for j, r in enumerate(cells):
                d[j] = float(r["address"]["ended_chrf"]) - np.array(
                    [r["raw"]["ended_chrf"], r["assistant"]["ended_chrf"], r["address"]["ended_wrong"]]
                )
            draw = np.random.default_rng(604230).integers(low=0, high=n, size=n * 10000).reshape(-1, n)
            freq = np.stack([np.bincount(u, minlength=n) for u in draw])
            samples = freq @ d / n
            ci = np.percentile(samples, [2.5, 97.5], axis=0)
            stats = {
                arm: dict(
                    lo=float(ci[0, i]),
                    hi=float(ci[1, i]),
                    delta=float(d[:, i].mean()),
                    gains=int((d[:, i] > 0).sum()),
                    losses=int((d[:, i] < 0).sum()),
                )
                for i, arm in enumerate(("raw", "assistant", "exchanged"))
            }
            # Exact signs come from the original summation order in the saved scorer.
            for arm in stats:
                compare(
                    {k: stats[arm][k] for k in ("lo", "hi", "delta")},
                    {k: report["address_minus"][arm][k] for k in ("lo", "hi", "delta")},
                )
            transfer = n >= 64 and min(stats["raw"]["lo"], stats["exchanged"]["lo"]) > 0
            replacement = (
                transfer
                and report["scores"]["address"]["ended"] * 10 >= 9 * n
                and stats["assistant"]["lo"] > -0.02
            )
            assert (transfer, replacement) == (report["transfer"], report["replacement"])
            decision["transfer"] &= transfer
            decision["replacement"] &= replacement
            details[key] = dict(n=n, comparisons=3)
    assert decision == observed["decision"]
    return details, decision


def main(pin):
    if not __debug__ or OUT.exists() or sha(assess.RESULT) != pin:
        raise ValueError("Check score receipt")
    start = perf_counter()
    root = data.cpu()
    report = read(assess.RESULT)
    assert all(sha(k) == v for k, v in report["code"].items())
    prompts, refs = assess.authenticated(report["freeze"])
    accepted, screen = historical()
    for r, q in zip(refs, prompts, strict=True):
        corpus, a, b = accepted[r["key"]]
        h, y, other = (
            ("Translate into English.", a, b) if r["direction"] == "en" else ("请翻译成中文。", b, a)
        )
        assert (r["corpus"], r["answer"], q["prompt"]) == (corpus, y, h + "\n" + other)
    ledger = list(gen.load_rows(assess.LEDGER, report["ledger"]))
    with torch.inference_mode():
        answers = replay(prompts, ledger, data.old.native_codec(), gen.redraw.FeedbackPen())
    cells, decision = verify(ledger, refs, report)
    cost = data.receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 3600
    write(
        OUT,
        dict(
            result=pin,
            recount=sha(Path(__file__)),
            cost=cost,
            decision=decision,
            groups=cells,
            positive_sentences=screen,
            pairs=len(accepted),
            native_replies=answers,
            grade_rows=len(ledger) * 5,
        ),
    )
    print(sha(OUT), decision, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
