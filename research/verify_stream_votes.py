"""Verify the unchanged training and query ledgers and the new answer-free input stream."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from time import perf_counter
from pathlib import Path
import sys

from research import emit_stream_votes as run, verify_stream_parallel_inputs as prior
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

ORIGINAL = "7a60a16ac6c02c6a57b758659c06a5ac2046dd9a39e4128fed304292d27a9f1d"
DOC = run.data.PUBLIC / "preflight.json"
HERE = "research/verify_stream_votes.py"


def previous():
    if not __debug__ or sha(prior.DOC) != ORIGINAL:
        raise ValueError("Need the first cache and query census")
    doc = read(prior.DOC)
    old = "research/emit_stream_parallel.py"
    marker = b"# The signed training manifest includes a fresh analytic gradient comparison.\n@torch.inference_mode(False)\n"
    new = Path(old).read_bytes()
    assert new.count(marker) == 1 and sha256(new.replace(marker, b"")).hexdigest() == doc["code"][old]
    assert all(sha(k) == v for k, v in doc["code"].items() if k != old)
    assert doc["registration"] == run.train.FIXED == sha(prior.run.train.REG)
    meta = read(prior.run.train.REG)
    assert meta == prior.run.train.manifest(meta["compiled"])
    assert prior.check_cache(meta) == doc["training"]
    assert prior.check_queries() == doc["queries"]
    return dict(original=ORIGINAL, after=sha(old), training=doc["training"], queries=doc["queries"])


def queries():
    total = Counter()
    seen = set()
    h = sha256()
    legal = storage = 0
    last = None
    for i, (s, q, p) in enumerate(run.requests()):
        ident = s["section"], s["index"]
        assert (
            s["sizes"] == [len(q), len(p)]
            and s["q_pixels"] == q.fingerprint
            and s["p_pixels"] == p.fingerprint
        )
        if i % 2 == 0:
            assert s["view"] == "intact" and ident not in seen
            seen.add(ident)
            last = s
            total[s["section"]] += 1
        else:
            assert s == (last | dict(view="erased"))
        storage += 4 * 96 * len(p)
        legal += sum(min(i, 96) for i in range(1, len(p) + 1))
        h.update(bytes.fromhex(q.fingerprint) + bytes.fromhex(p.fingerprint))
    assert total == run.SECTIONS and i + 1 == 2 * sum(total.values())
    return dict(
        questions=total,
        answers=(i + 1) * len(run.ARMS),
        measurements=i + 1,
        all_images=h.hexdigest(),
        legal=legal * len(run.ARMS),
        score_bytes=storage * len(run.ARMS),
    )


def main(reg, archive, checks):
    cg = cpu()
    start = perf_counter()
    if DOC.exists() or not reg or sha(run.train.REG) != reg:
        raise ValueError("Need unchanged registration")
    manifest = read(run.train.REG)
    assert run.train.manifest(manifest["compiled"]) == manifest
    run.screen.core.opened(archive, run.SOURCE)
    run.screen.released(checks, run.SOURCE, archive)
    old = previous()
    print("prior", old["queries"]["measurements"], flush=True)
    usage = queries()
    report = dict(
        registration=reg,
        previous=old,
        source=run.SOURCE,
        language=archive,
        checks=checks,
        queries=usage,
        code={k: sha(k) for k in [HERE, prior.HERE, *run.CODE]},
        cost=receipt(cg, start),
    )
    write(DOC, report)
    print("verified", sha(DOC), usage, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
