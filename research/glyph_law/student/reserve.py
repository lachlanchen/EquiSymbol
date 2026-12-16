"""Screen the remaining bilingual population before either small writer is fit."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from collections import Counter

from research.emit_stream_inline import cpu, receipt
from research.glyph_law import reserve as prior, inputs as src
from research.glyph_law.reserve import base
from research.stream_legend import read, sha, write

PUBLIC = prior.PUBLIC / "student"
LOCAL = prior.LOCAL / "student"
SOURCE = LOCAL / "additional"
PANEL = PUBLIC / "additional.json"
RULE = PUBLIC / "protocol.md"
PROTOCOL = "d066efd9590e468aaf2e9d5fe482b9615c955d599aa82a203a3070dfe963ee23"


def vocabulary(rows):
    return {base.panel.norm(r[k]) for r in rows for k in base.LANG}


def choose(pool, hits, previous, count=112):
    seen = set(previous)
    result, summary = [], {}
    for corpus in base.CORPORA:
        stat = summary[corpus] = Counter()
        ranked = sorted(
            (i for i, r in enumerate(pool) if r["corpus"] == corpus), key=lambda i: pool[i]["rank"]
        )
        for i in ranked:
            row = pool[i]
            terms = vocabulary([row])
            if any(hits[i]):
                stat["screened_out"] += 1
            elif len(terms) != 2 or terms & seen:
                stat["previous_or_duplicate"] += 1
            elif stat["selected"] == count:
                stat["surplus"] += 1
            else:
                stat["selected"] += 1
                result.append(row)
                seen.update(terms)
        assert sum(stat.values()) == len(ranked)
    assert len(seen) == len(previous) + 2 * len(result)
    return result, summary


def reconstruct():
    original = prior.verify(src.PANEL)
    for name, digest in original["files"].items():
        assert sha(prior.SOURCE / (name + ".json")) == digest
    pool, hits, blocked, old = prior.reconstruct()
    second, stats = prior.choose(pool, hits, blocked | vocabulary(old))
    assert stats == original["summary"] and second == read(prior.SOURCE / "rows.json")
    rows, summary = choose(pool, hits, blocked | vocabulary(old + second))
    assert len({r["key"] for r in rows + old + second}) == len(rows + old + second)
    return rows, summary, dict(pool=len(pool), first=len(old), second=len(second))


def verify(pin):
    if not __debug__ or sha(PANEL) != pin or sha(RULE) != PROTOCOL:
        raise ValueError("Verify the additional cohort before use")
    record = read(PANEL)
    assert record["protocol"] == PROTOCOL and record["code"] == sha(__file__)
    assert record["previous"] == src.PANEL == sha(prior.PANEL)
    assert record["files"]["prompts"] == sha(SOURCE / "prompts.json")
    assert record["qualified"]
    return record


def prompts(pin):
    record = verify(pin)
    asks = read(SOURCE / "prompts.json")
    assert len(asks) == 2 * record["pairs"] == len({p["id"] for p in asks})
    assert all(set(p) == {"id", "tokens", "prompt"} for p in asks)
    return asks


def main():
    start = perf_counter()
    cap = cpu()
    if not __debug__ or sha(RULE) != PROTOCOL or PANEL.exists() or SOURCE.exists():
        raise RuntimeError("Check prospectivity and preserve existing records")
    rows, stats, previous = reconstruct()
    counts = {c: s["selected"] for c, s in stats.items()}
    asks, refs = base.materialize(rows)
    assert len(asks) == len(refs) == 2 * len(rows)
    for i, (p, t) in enumerate(zip(asks, refs, strict=True)):
        r = rows[i // 2]
        assert p["id"] == t["id"] and r["key"] == t["key"] and r[t["direction"]] == t["answer"]
    LOCAL.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=LOCAL) as tmp:
        dest = Path(tmp) / "assets"
        dest.mkdir()
        files = {}
        for name, data in dict(rows=rows, prompts=asks, answers=refs).items():
            path = dest / (name + ".json")
            write(path, data)
            files[name] = sha(path)
        cost = receipt(cap, start)
        assert not cost["swap_bytes"] and cost["seconds"] < 5400
        dest.rename(SOURCE)
        ok = all(96 <= counts[c] <= 112 for c in base.CORPORA)
        write(
            PANEL,
            dict(
                previous=src.PANEL,
                protocol=PROTOCOL,
                code=sha(__file__),
                original=previous,
                summary=stats,
                pairs=len(rows),
                counts=counts,
                files=files,
                qualified=ok,
                cost=cost,
            ),
        )
    if ok:
        assert prompts(sha(PANEL)) == asks
    print("terminal", sha(PANEL), counts, ok, cost, flush=True)


if __name__ == "__main__":
    main()
