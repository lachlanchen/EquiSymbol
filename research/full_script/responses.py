"""Compare at fixed batch membership. No access to reference answers."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo

import torch
from safetensors.torch import load_file

from equisymbol.full_script import alphabet as a, model
from equisymbol.answer_runs import tape, decoder, release
from equisymbol.phrase_ink import restore
from research.phrase_ink import learn
from research.answer_runs import course, emit
from . import study as s
from .study import previous as p, c

RECORDS = "shared.jsonl.gz"
ART = "replies.zip"
CODE = [s.R / "responses.py"]


def inputs(photos, old, new):
    for first, second in zip(
        emit.units(photos, old), emit.units(photos, new), strict=True
    ):
        (r, b, _), (r2, d, _) = first, second
        assert r == r2 and b and b.within and d
        some = False
        for key in ("page", "question"):
            pre, post = getattr(b, key), getattr(d, key)
            assert a.confirm(pre, post, len(old.ink.names))
            some |= a.changed(post, old)
        assert some == ((b.page, b.question) != (d.page, d.question))
        yield first, second, some


def stats(cases):
    result = Counter()
    for (r, b, _), (_, d, _), change in cases:
        result["pairs"] += 1
        result["different"] += int(change)
        result["large"] += int(not d.within)
        for label, item in [("old", b), ("new", d)]:
            seen = item.blocked()
            for name, n in seen.items():
                result[label + "_" + name] += n
            result[label + "_affected"] += int(any(seen.values()))
            result[label + "_runs"] += len(item.line)
    return dict(result)


def main(pin):
    t, b = s.begin("responses", *CODE, c.check(p.path("audit"), pin), gpu=True)
    audit = p.read("audit", pin)
    earlier = p.read("outputs", audit["outputs"])
    previous = list(p.rows(earlier, emit.BOOK))
    assert earlier["issued"] == earlier["inputs"] == len(previous) == 1910
    cam = p.read("camera", earlier["camera"])
    fit = p.read("fit", earlier["fit"])
    assert (
        earlier["fit"] == release.FIT and fit["files"][learn.WEIGHTS] == release.READING
    )
    old = course.tapes()
    new = a.expand(old)
    meta = a.manifest(old, new)
    cases = list(inputs(cam, old, new))
    counts = stats(cases)
    assert counts["pairs"] == len(previous) and counts["old_affected"] == 367
    assert meta["singles"] == meta["forms"] == 1834
    batches = list(emit.groups([k[0] for k in cases]))
    assert len(batches) == earlier["units"] and sum(map(len, batches)) == len(previous)
    changed = [g for g in batches if any(cases[i][-1] for i in g)]
    print("groups", len(changed), counts, flush=True)
    board = p.earlier.energy.energy()
    start = perf_counter()
    net = tape.rotary(restore.restore(old.abc, seed=p.SEED))
    assert learn.signature(net) == fit["initial"]
    net.load_delta(load_file(str(p.file(fit, learn.WEIGHTS))))
    net.eval()
    net.enable(True)
    assert learn.signature(net) == fit["terminal"]
    torch.cuda.synchronize()
    t0 = perf_counter()
    joint = model.Extension.install(old, new, net)
    pen = decoder.Writer(new, joint)
    torch.cuda.synchronize()
    t1 = perf_counter()
    log = []
    tally = Counter()
    parity = Counter()
    seen = set()
    for i, ((r, _, _), (_, d, _), affected) in enumerate(cases):
        assert (
            r["index"] == previous[i]["index"] == i and r["case"] == previous[i]["case"]
        )
        inherited = previous[i]["arms"]["trained_page"]
        log.append(
            dict(
                index=i,
                changed=affected,
                positions=len(d.line),
                unknown=d.blocked(),
                reply=None if affected else inherited,
                control=None,
                missing=not d.within,
            )
        )

    def run(fp):
        with ZipFile(fp, "w") as z:

            def save(blob):
                digest = c.digest(blob)
                if digest not in seen:
                    z.writestr(ZipInfo(digest + ".eqr"), blob)
                    seen.add(digest)
                return digest

            for j, group in enumerate(changed):
                # No clipping. Retain an excessive-width input as a recorded failure.
                ordered = [i for i in group if cases[i][1][1].within]
                if not ordered:
                    continue
                batch = emit.interval(new, [cases[i][1] for i in ordered])
                drafts = pen.batch(batch, "page")
                for i, item in zip(
                    ordered, emit.collect(drafts, save, tally), strict=True
                ):
                    row = log[i]
                    if row["changed"]:
                        row["reply"] = item
                    else:
                        row["control"] = item
                        parity["comparisons"] += 1
                        prior = row["reply"]
                        for k in (
                            "text",
                            "interval",
                            "quote",
                            "packet",
                            "stop",
                            "status",
                        ):
                            parity[k] += int(prior[k] == item[k])

                        def seq(x):
                            return [v["action"] for v in x["decisions"]]

                        parity["actions"] += int(seq(prior) == seq(item))
                if (j + 1) % 12 == 0:
                    print(
                        "batch",
                        j + 1,
                        len(changed),
                        tally["issued"],
                        round(perf_counter() - t1, 2),
                        flush=True,
                    )

    files = {ART: c.install(s.W / ART, run)}
    torch.cuda.synchronize()
    seconds = perf_counter() - t1
    assert learn.signature(net) == fit["terminal"]
    assert all((d["reply"] is None) == d["missing"] for d in log)
    files[RECORDS] = c.rows(s.W / RECORDS, log)
    print(tally, parity, flush=True)
    s.finish(
        "responses",
        t,
        b,
        board=board,
        files=files,
        previous=pin,
        outputs=audit["outputs"],
        camera=earlier["camera"],
        fit=earlier["fit"],
        alphabet=meta,
        fields=counts,
        computed=dict(tally),
        controls=dict(parity),
        batches=len(changed),
        restore_s=t0 - start,
        extension_s=t1 - t0,
        seconds=seconds,
        weights=net.count(),
        extra=joint.rows.numel(),
        unique=len(seen),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
