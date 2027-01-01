"""Check the actual tape against the original writer and independent quantization."""

from base64 import b64decode
import sys
import numpy as np
from safetensors.numpy import load_file
import torch

from equisymbol.ink_translation.reading import Input
from research.ink_translation import emit, course, book
from . import study as s, numeric, session
from .study import c, trained

LOG = "calibration.jsonl.gz"


def calibration(training):
    rows = course.open_data(training)
    ids = c.read(trained.file(training, course.PARTS))["calibration"]
    assert all(i % 1024 == 0 for i in ids)
    first = min(ids, key=lambda i: int(rows[i]["meta"][0]))
    last = max(ids, key=lambda i: int(rows[i]["meta"][0]))
    for i in dict.fromkeys(ids[:8] + [first, last]):
        ex = rows[i]
        m, _, n = ex["meta"][:3]
        yield str(i), ex["clean"][:m].tolist(), ex["reply"][:n].tolist()
    # Missing source symbols and the two request boundaries are diagnostic.
    yield "missing", [1, 3, 2], [1]
    yield "maximum", [1] + [3] * 94 + [2], [1]


def decode(rec):
    def floats(enc):
        return np.frombuffer(b64decode(enc, validate=True), "<f4")

    scores = np.stack(list(map(floats, rec["scores"])))
    states = np.stack(list(map(floats, rec["states"])))
    enc = floats(rec["encoder"]).reshape(-1, 512)
    assert (
        np.isfinite(enc).all()
        and np.isfinite(scores).all()
        and np.isfinite(states).all()
    )
    assert rec["chosen"] == (scores.argmax(axis=1) + 1).tolist()
    return enc, states, scores


def stats(ref, test):
    gap = np.abs(test.astype("f8") - ref).max(axis=1)
    top = np.partition(ref, -2, axis=1)[:, -2:]
    margin = top[:, 1].astype("f8") - top[:, 0]
    certified = margin > 2 * gap
    change = np.argmax(ref, axis=1) != np.argmax(test, axis=1)
    assert not np.any(change & certified)
    return dict(
        decisions=len(ref),
        changed=int(change.sum()),
        certified=int(certified.sum()),
        max_error=float(gap.max()),
        largest_switched_margin=float(margin[change].max(initial=0.0)),
        gaps=gap.tolist(),
        margins=margin.tolist(),
    )


@torch.no_grad()
def main(pin):
    torch.set_num_threads(1)
    t, b = s.begin(
        "calibration",
        c.check(s.path("export"), pin),
        s.R / "calibrate.py",
        s.R / "session.py",
        s.R / "numeric.py",
        session.CLIENT,
        *(
            trained.R / (x + ".py")
            for x in ("book", "emit", "train", "course", "parity")
        ),
        *(trained.E / (x + ".py") for x in ("model", "addresses", "reading")),
    )
    d = s.read("export", pin)
    training = trained.read("course", d["course"])
    tables = c.read(trained.file(trained.read("book", d["book"]), book.FILE))
    pipe = Input(tables)
    setup = trained.read(d["arm"], d["trained"])
    native = emit.fetch(setup, d["arm"], tables)
    weights = load_file(s.weights(d))
    reference = numeric.Parallel(weights)
    stats_all = []
    n = 0
    check = []
    with session.Session(d, enable_probe=True) as runner:
        for idx, ids, actual in calibration(training):
            prefix = [0] + actual[:-1]
            reading, states, scores = decode(runner.probe(ids, prefix))
            e, h, u = reference.predict(ids, prefix)
            original, _ = native(torch.tensor([ids]), torch.tensor([prefix]))
            original = original[0, :, 1:].detach().numpy()
            assert (
                reading.shape == e.shape
                and h.shape == states.shape
                and scores.shape == original.shape == u.shape
            )
            trial = dict(
                index=idx,
                source=len(ids),
                prefix=len(prefix),
                encoder=float(np.max(np.abs(e - reading))),
                state=float(np.max(np.abs(h - states))),
                parallel=stats(u, scores),
                full=stats(original, scores),
            )
            stats_all.append(trial)
            n += len(prefix)
            if idx.isdigit():
                src = pipe.table.unpack(ids)
                page = pipe.ink.packet([v - 30 for v in src])
                free = runner.ask(page)
                assert free["parts"][0]["ids"] == ids and free["status"] == "ready"
                assert free["decisions"][0] == int(scores[0].argmax()) + 1
                assert not free["anonymous"]
                if free["history"]:
                    observed = pipe.ink.reopen(free["output"])
                    assert observed == free["history"]
                    a = observed[0]
                    other = 2 + (a - 1) % 8286
                    edited = runner.ask(page, edit=pipe.ink.packet([other]))
                    assert (
                        edited["decisions"][0] == a
                        and edited["history"][0] == other
                        and edited["parts"][0]["edits"] == 1
                    )
                    restored = pipe.ink.reopen(edited["output"])
                    assert restored == edited["history"]
                    changed = decode(runner.probe(ids, [0, other]))[2][1]
                    nochange = decode(runner.probe(ids, [0, a]))[2][1]
                    assert np.max(np.abs(changed - nochange)) > 0
                    assert edited["decisions"][1] == int(changed.argmax()) + 1
                    assert free["decisions"][1] == int(nochange.argmax()) + 1
                    check.append(
                        dict(
                            index=idx,
                            input=c.digest(page),
                            emitted=c.digest(free["output"]),
                            new=c.digest(edited["output"]),
                            next=edited["decisions"][1] != free["decisions"][1],
                            suffix=restored[1:] != observed[1:],
                            max_delta=float(np.max(np.abs(changed - nochange))),
                        )
                    )
    assert check
    summary = {}
    for tag in ("parallel", "full"):
        summary[tag] = dict(
            changed=sum(r[tag]["changed"] for r in stats_all),
            certified=sum(r[tag]["certified"] for r in stats_all),
            largest_switched_margin=max(
                r[tag]["largest_switched_margin"] for r in stats_all
            ),
            max_error=max(r[tag]["max_error"] for r in stats_all),
        )
    print(n, summary, flush=True)
    s.finish(
        "calibration",
        t,
        b,
        export=pin,
        files={LOG: c.rows(s.W / LOG, stats_all)},
        total=n,
        number=len(stats_all),
        summary=summary,
        engine=runner.init,
        encoder=max(z["encoder"] for z in stats_all),
        state=max(z["state"] for z in stats_all),
        replacements=len(check),
        next_changes=sum(x["next"] for x in check),
        suffix_changes=sum(x["suffix"] for x in check),
        cases=check,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
