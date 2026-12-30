"""Reconstruct every actual multimodal input and reply prior to scoring."""

from collections import Counter
import sys
from zipfile import ZipFile
import torch
from research.article_answers import seal as prior
from . import input as p, emit, study as s
from .study import c

LOG = "answers.jsonl.gz"


def replay(proc, source, plans, session, tallies):
    pins = dict(
        session["bindings"], source=session["source"], writer=session["package"]
    )
    assert set(session["files"]) == {emit.name(j) for j in range(len(plans))}
    for i, doc in enumerate(plans):
        with ZipFile(s.file(session, emit.name(i))) as z:
            data = emit.common.index(z, pins, doc)
            for q, r in zip(doc["calls"], data["calls"], strict=True):
                rec = {}
                for obs in r["results"]:
                    arm = obs["arm"]
                    entry = q["arms"][arm]
                    if not q["source"] or not entry["fields"]:
                        assert (
                            obs["failure"] == "no field"
                            and obs["skipped"]
                            and "record" not in obs
                        )
                        out = dict(
                            valid=False,
                            stop="absent",
                            route="absent",
                            text=None,
                            marks=0,
                            fields=[],
                            locations=[],
                            steps=0,
                            elapsed=0.0,
                            paper=entry["paper"],
                        )
                    else:
                        assert not obs.get("skipped")
                        out = prior.replay(proc, source, q, entry, obs, z)
                    assert (
                        out["paper"] == entry["paper"]
                        and out["locations"] == out["fields"]
                    )
                    assert (out["paper"] != doc["paper"]) == (arm == "other")
                    rec[arm] = out
                    tallies[rec[arm]["route"]] += 1
                assert set(rec) == set(s.ARMS)
                yield dict(
                    group=doc["group"],
                    id=doc["paper"],
                    question=q["key"],
                    at=q["at"],
                    serial=q["serial"],
                    responses=rec,
                )
        if (i + 1) % 8 == 0:
            print(i + 1, tallies.total(), flush=True)


def main(pin):
    t, b = s.begin(
        "seal",
        s.path("read"),
        s.path("sources"),
        "research/article_answers/seal.py",
        "research/article_answers/emit.py",
    )
    run = s.read("read", pin)
    assert run["package"] == s.PACKAGE
    data, path = p.inputs(run["source"])
    torch.set_num_threads(1)
    proc = prior.AutoProcessor.from_pretrained(
        prior.release.ROOT, local_files_only=True
    )
    tally = Counter()
    with ZipFile(path) as z:
        h = c.rows(s.W / LOG, replay(proc, p.Pages(z), data, run, tally))
    assert tally.total() == 4 * s.TOTAL
    assert sum(1 for _ in c.consume(s.W / LOG, h)) == s.TOTAL
    s.finish(
        "seal",
        t,
        b,
        read=pin,
        source=run["source"],
        files={LOG: h},
        verified=True,
        counts=dict(tally),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
