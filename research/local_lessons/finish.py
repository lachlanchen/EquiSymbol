"""Validate the completed second half directly from the three saved checkpoints."""

from pathlib import Path
import sys

from equisymbol import learn_pages as learn
from . import study as s
from .study import c

FIT = "b681cf82d2ca2694743a1f99bc822b3b7b4cb356afe16f8b185da9e2ac5f5062"
LOG = "385f2458bd5f4d67027c8fec5e5357f5b3bcb3f4ee5ecb676a238a374ba0474c"


def main(stamp):
    stage = "terminal"
    location = s.STATE
    t = s.begin(stage)
    prev = s.read("audit", stamp)
    middle = s.read("first", prev["predecessor"])
    data = prev["data"]
    assert data == middle["data"]
    log = c.HOME / "equisymbol-lessons-terminal-27.log"
    c.check(log, LOG)
    clean = s.A / "terminal.log"
    original = (
        log.read_text()
        .replace(str(Path.cwd()), ".")
        .replace(str(Path.home() / "miniconda3"), "$PREFIX")
    )
    assert original.endswith("AssertionError\n") and str(Path.home()) not in original
    assert (
        "update 256 of 256 distance 0.34953 loss 0.92651 s 1376.35 mem 19424"
        in original
    )
    if not clean.exists():
        clean.write_text(original)
    assert clean.read_text() == original
    args = [
        s.R / "finish.py",
        s.R / "train.py",
        "research/train_stream_corpus.py",
        clean,
        s.path("data"),
        s.path("first"),
        s.path("audit"),
    ]
    corpus = s.read("data", data)
    assert corpus["ready"]
    c.check(s.TRAIN, corpus["files"]["train"])
    _, names = learn.inspect(s.TRAIN)
    assert c.digest(learn.encoded(names)) == corpus["files"]["order"]
    n = len(names)
    assert n % 16 == 0 and n >= 512
    mid = n // (learn.BATCH * 2)
    bound = s.bind(*args)
    earlier, prior = learn.restore(s.MIDDLE, middle["summary"]["receipt"])
    audit, check = learn.restore(s.SAMPLE, prev["summary"]["receipt"])
    state, info = learn.restore(location, FIT)
    brief = learn.brief(info)
    assert brief["receipt"] == FIT and state.identity == brief["state_sha256"]
    assert earlier.identity == middle["summary"]["state_sha256"] and earlier.step == mid
    assert audit.identity == prev["summary"]["state_sha256"] and audit.step == mid + 1
    assert state.step == 2 * mid and info["progress"]["resumed_after"] == mid
    assert prior["config"] == check["config"] == info["config"]
    assert prev["components"] == middle["components"]
    assert prev["parameters"] == middle["parameters"]
    counts = prev
    p = info["progress"]
    assert p["completed"] and p["length"] == n
    assert p["data"] == corpus["files"]["order"]
    rows = p["updates"]
    assert p["loaded"] == earlier.identity
    assert p["start"] == middle["start"] == prev["start"]
    assert len(rows) == state.step and state.examples == len(rows) * learn.BATCH
    assert rows[mid]["first_state_sha256"] == audit.identity
    # Both side effects already finished. Restore the same wire types for comparison.
    assert prior["progress"]["updates"] == rows[:mid]
    assert check["progress"]["updates"] == rows[: mid + 1]
    chain = learn.PLANE
    for j, x in enumerate(rows):
        assert x["step"] == j + 1 and x["examples"] == (j + 1) * learn.BATCH
        chain = c.digest(
            learn.encoded(
                [chain, j + 1, names[j * learn.BATCH : (j + 1) * learn.BATCH]]
            )
        )
        assert chain == x["chain"] and x["distance"] <= learn.RADIUS
    assert chain == state.chain
    stats = [a for x in rows for a in x["measurements"]]
    assert all(1 <= a[2] <= 48 and a[1] > 0 for a in stats)
    s.publish(
        stage,
        t,
        bound,
        predecessor=stamp,
        data=data,
        start=p["start"],
        summary=brief,
        config=info["config"],
        components=counts["components"],
        parameters=counts["parameters"],
        learned=learn.rotate.COUNT,
        board=[None, None],
        joules=None,
        peak=None,
        reserved=None,
        elapsed=p["run_seconds"],
        load=None,
        elapsed_basis="Saved training loop, excludes the model load and final save",
        recovery=dict(
            process="equisymbol-lessons-terminal-27",
            invocation="071582b5237f41a2bcb96b7ca397b2ea",
            original_exit=1,
            original_log=LOG,
            public_log="terminal.log",
            peak_mib_floor=19424,
            process_us=9670492519538 - 9669108788189,
            memory_peak=7800532992,
            swap_peak=0,
            cpu_ns=1355218855000,
            reason="After saving the state, train.py compared restored JSON lists against live tuples at step 129. All comparisons here use independently reloaded records. Unwritten device counters are unavailable.",
            closure_cost="cost measures only this verification on CPU",
        ),
        sizes={k.name: k.stat().st_size for k in location.iterdir()},
        appearance=state.chain,
        completed=p["completed"],
        repeated=stage == "terminal",
        observed=dict(
            turns=len(stats),
            actions=sum(x[2] for x in stats),
            positions=sum(x[1] + x[2] - 1 for x in stats),
            loss=sum(x[0] for x in stats) / len(stats),
            max_radius=max(x["distance"] for x in rows),
            restricted=sum(x["constrained"] for x in rows),
            proposed=max(x["proposed"] for x in rows),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
