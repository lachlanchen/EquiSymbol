"""Take a fresh sample from the full, previously screened bilingual population."""

from collections import Counter
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np

from research.emit_stream_inline import cpu, receipt
from research import reserve_ilm_external as base
from research.stream_legend import read, write, sha

PUBLIC = Path("evidence/stream-v1/page-encoder/writing/glyph-law/")
LOCAL = Path(".local/stream-v1/page-encoder/writing/glyph-law/")
SOURCE = LOCAL / "translations"
PLAN = "e6f48dc6b411df60d3679ae9f378493f68846cce651921cc54c6df1bfd5f3316"
PRIOR = "b9d52f71c06d13c77335ab0de2b01f03a983e20e72d59d68133a4249b0b5daf8"
PANEL = PUBLIC / "translations.json"


def reconstruct():
    assert __debug__ and sha(PUBLIC / "reserve.md") == PLAN and sha(base.MANIFEST) == PRIOR
    old = read(base.MANIFEST)
    blocked, pins = base.avoid()
    # Every source binding must still be the original one. Rebuild even
    # rejected positions in the same order before applying the bit vector.
    assert json.loads(json.dumps(base.bindings(pins))) == old["bindings"]
    for name, digest in old["files"].items():
        assert digest == sha(base.LOCAL / (name + ".json"))
    pool, stats = base.candidates(blocked, base.raw())
    assert stats == old["eligibility"]
    storage = read(base.LOCAL / "proof.json")
    positive = np.asarray(storage["hits"], dtype=bool)
    assert positive.shape == (len(pool), 2) and positive.tolist() == storage["hits"]
    roster, counts = base.select(pool, positive, blocked)
    assert counts == old["selection"] and roster == read(base.LOCAL / "origins.json")
    for name, data in zip(("prompts", "references"), base.materialize(roster), strict=True):
        assert data == read(base.LOCAL / (name + ".json"))
    return pool, positive, blocked, roster


def choose(pool, hits, previous):
    seen = set(previous)
    choice = {}
    rows = []
    for corpus in base.CORPORA:
        stat = Counter()
        choice[corpus] = stat
        indices = sorted(
            (i for i, v in enumerate(pool) if v["corpus"] == corpus), key=lambda i: pool[i]["rank"]
        )
        for i in indices:
            r = pool[i]
            terms = {base.panel.norm(r[k]) for k in base.LANG}
            if any(hits[i]):
                stat["overlap"] += 1
            elif len(terms) != 2 or terms & seen:
                stat["previous_or_duplicate"] += 1
            elif stat["admitted"] >= 512:
                stat["surplus"] += 1
            else:
                stat["admitted"] += 1
                rows.append(r)
                seen.update(terms)
        assert sum(stat.values()) == len(indices)
    assert len(seen) == len(previous) + 2 * len(rows)
    return rows, choice


def verify(pin):
    if not __debug__ or sha(PANEL) != pin:
        raise ValueError("Original selection digest required")
    report = read(PANEL)
    assert report["accepted"] and report["registration"] == PLAN == sha(PUBLIC / "reserve.md")
    assert report["previous"] == PRIOR == sha(base.MANIFEST)
    assert report["code"] == sha(__file__)
    assert report["files"]["prompts"] == sha(SOURCE / "prompts.json")
    return report


def prompts(pin):
    report = verify(pin)
    asks = read(SOURCE / "prompts.json")
    assert len(asks) == 2 * report["pairs"] == len(set(r["id"] for r in asks))
    assert all(set(r) == {"id", "prompt", "tokens"} for r in asks)
    return asks


def main():
    start = perf_counter()
    cap = cpu()
    if PANEL.exists() or SOURCE.exists():
        raise FileExistsError("Preserve original translations")
    pool, hits, seen, earlier = reconstruct()
    used = seen | {base.panel.norm(row[k]) for row in earlier for k in base.LANG}
    rows, summary = choose(pool, hits, used)
    assert not ({r["key"] for r in earlier} & {r["key"] for r in rows})
    ranks = Counter()
    small = []
    # The optional small group is identified by opaque request IDs only.
    asks, answers = base.materialize(rows)
    assert len(answers) == len(asks) == 2 * len(rows)
    for i, row in enumerate(rows):
        c = row["corpus"]
        if ranks[c] < 128:
            small.extend([v["id"] for v in asks[2 * i : 2 * i + 2]])
        ranks[c] += 1
        for u, v in zip(asks[2 * i : 2 * i + 2], answers[2 * i : 2 * i + 2], strict=True):
            assert u["id"] == v["id"] and v["key"] == row["key"] and row[v["direction"]] == v["answer"]
    ok = all(256 <= ranks[c] <= 512 for c in base.CORPORA)
    LOCAL.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=LOCAL) as tmp:
        src = Path(tmp) / "assets"
        src.mkdir()
        files = {}
        for k, data in dict(prompts=asks, answers=answers, rows=rows, diagnostics=small).items():
            path = src / (k + ".json")
            write(path, data)
            files[k] = sha(path)
        cost = receipt(cap, start)
        assert not cost["swap_bytes"] and cost["seconds"] < 2700
        src.rename(SOURCE)
        write(
            PANEL,
            dict(
                previous=PRIOR,
                registration=PLAN,
                code=sha(__file__),
                screened=len(pool),
                excluded=len(earlier),
                summary=summary,
                pairs=len(rows),
                counts=ranks,
                files=files,
                accepted=ok,
                cost=cost,
            ),
        )
    if ok:
        assert prompts(sha(PANEL)) == asks
    print("terminal", sha(PANEL), ranks, ok, cost, flush=True)


if __name__ == "__main__":
    main()
