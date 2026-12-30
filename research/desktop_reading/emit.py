"""Re-use the original inference and serialization, one CPU, new addresses."""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import sys
import torch

from research.stream_camera import delivery as sample, emit, seal
from research.paired_type import delivery, emit as mixed
from . import study as s
from .study import c


def directory(mode):
    return emit.s if mode == "english" else mixed.s


def previous(mode, pin):
    source = directory(mode)
    doc = source.read("delivery", pin)
    check = source.read("check", doc["check"])
    assert check["verified"]
    result = source.read("result", check["result"])
    arch = source.read("seal", result["seal"])
    assert arch["verified"]
    prior = source.read("read", arch["read"])
    if mode == "english":
        assert result["qualifies"] and pin == s.ENGLISH
        assert not doc["identical"] and len(doc["records"]) == 60
    else:
        assert mode == "bilingual"
        assert doc["optics"] and not doc["interchangeable"]
        assert doc["optics"]["arm"] == result["decision"]["selected"]
    return prior, arch, doc, result


def bindings(mode, pin, original):
    source = directory(mode)
    fixed = [
        "research/stream_camera/seal.py",
        "research/stream_camera/delivery.py",
        "research/paired_type/delivery.py",
        "research/paired_type/emit.py",
        "research/stream_camera/emit.py",
        s.R / "emit.py",
        c.check(source.path("delivery"), pin),
    ]
    return [
        *fixed,
        *(
            emit.bindings(original["render"])
            if mode == "english"
            else mixed.bindings(original["training"], original["roster"])
        ),
    ]


def requests(mode, old):
    if mode == "english":
        for body in emit.request_set(old["render"])[0]:
            yield {}, body
    else:
        for (method, donor, read), body in mixed.requests(mixed.records(old["roster"])):
            yield dict(method=method, displaced=donor, read=read), body


def restore(mode, old):
    if mode == "english":
        base, reader = emit.native("cpu")
        return {
            "region": base,
            "clean": base,
            "stream": reader,
            "typed": reader,
            "displaced": reader,
        }
    fit = mixed.s.read("restore", old["training"])
    _, weights, _ = mixed.audit.claims(fit["training"]["table"])
    return mixed.restored(weights, "cpu", False)


def run(mode, pin):
    archive, log = s.keys(mode)
    old, *_ = previous(mode, pin)
    t, b = s.begin(mode, *bindings(mode, pin, old))
    torch.set_num_threads(1)
    tic = perf_counter()
    readers = restore(mode, old)
    load = perf_counter() - tic
    seen = set()
    stats = Counter()
    total = 0.0
    with ZipFile(s.W / archive, "x") as z:

        def add(blob, compact=False):
            code = c.digest(blob)
            if code not in seen:
                z.writestr(
                    code, blob, compress_type=ZIP_DEFLATED if compact else ZIP_STORED
                )
                seen.add(code)
            return code

        def records():
            nonlocal total
            for tag, req in requests(mode, old):
                reader = readers[tag.get("method", req[2])]
                reply = emit.run_case(reader, *req, add, lambda: None)
                stats.update(r["stop"] for r in reply["events"])
                stats["sessions"] += 1
                total += reply["seconds"]
                if stats["sessions"] % 64 == 0:
                    assert (s.W / archive).stat().st_size < 3 << 30
                    print(mode, dict(stats), round(total, 1), flush=True)
                yield reply | tag

        digest = c.rows(s.W / log, records())
    assert stats["sessions"] == (1728 if mode == "english" else 3328)
    s.finish(
        mode,
        t,
        b,
        delivery=pin,
        counts=stats,
        files={log: digest, archive: c.sha(s.W / archive)},
        seconds=total,
        restore=load,
        blobs=len(seen),
    )


def verify(mode, pin):
    archive, log = s.keys(mode)
    doc = s.read(mode, pin)
    old, _, application, _ = previous(mode, doc["delivery"])
    stage = "seal-" + mode
    t, b = s.begin(stage, s.R / "emit.py", c.check(s.path(mode), pin))
    source = directory(mode)
    oldzip, oldlog = (
        (emit.MEDIA, emit.LOG) if mode == "english" else (mixed.ZIP, mixed.LOG)
    )
    expected = source.rows(old, oldlog)
    register = seal.bank()
    sample_rows = []
    oldsample = {}
    wanted = {}
    if mode == "english":
        origin = source.read("render", old["render"])
        wanted = sample.subset(source.read("source", origin["source"])["cases"])
        oldsample = {
            (r["position"], r["arm"], r["view"]): r["results"]
            for r in application["records"]
        }
    fields = Counter()
    metrics = Counter()
    changes = []
    with ZipFile(s.file(doc, archive)) as z, ZipFile(source.file(old, oldzip)) as gz:

        class Blobs:
            def __getitem__(self, key):
                return z.read(key)

        local = Blobs()
        checker = seal.Packets(z)
        for (tag, req), trial, prior in zip(
            requests(mode, old), s.rows(doc, log), expected, strict=True
        ):
            assert all(prior[k] == trial[k] == v for k, v in tag.items())
            assert all(
                prior[k] == trial[k]
                for k in ("id", "position", "arm", "view", "source", "questions")
            )
            checker.run(req, trial, register)
            key = (trial["position"], trial["arm"], trial["view"])
            sample_case = trial["id"] in wanted and trial["arm"] in (
                "stream",
                "typed",
                "clean",
            )
            for j, (event, ref) in enumerate(
                zip(trial["events"], prior["events"], strict=True)
            ):
                answer, diffs, err = delivery.compare(event, ref, local, gz)
                metrics["turns"] += 1
                metrics["same_delivery"] += int(not answer)
                metrics["same_all"] += int(not diffs)
                fields.update(diffs)
                token = dict(
                    index=trial["position"],
                    arm=tag.get("method", trial["arm"]),
                    displaced=tag.get("displaced", False),
                    view=trial["view"],
                    turn=j,
                    answer=answer,
                    fields=diffs,
                    probability=err,
                )
                if diffs:
                    changes.append(token)
                if sample_case:
                    first = oldsample[key][j]
                    sample_rows.append(
                        dict(
                            **token,
                            previous=first["delta"],
                            complete=first["returned"],
                            drift_check=abs(err - first["absolute"])
                            if err is not None and first["absolute"] is not None
                            else None,
                        )
                    )
        assert (
            len(z.infolist()) == len(checker.keys) == doc["blobs"]
            and set(z.namelist()) == checker.keys
        )
        assert all(checker.n[k] == v for k, v in doc["counts"].items())
    assert len(sample_rows) == (120 if mode == "english" else 0)
    name = "changes-" + mode + ".jsonl.gz"
    s.finish(
        stage,
        t,
        b,
        source=pin,
        sessions=doc["counts"]["sessions"],
        checked=checker.n,
        fields=fields,
        totals=metrics,
        sample=sample_rows,
        files={name: c.rows(s.W / name, changes)},
        verified=True,
    )


if __name__ == "__main__":
    {
        "english": run,
        "bilingual": run,
        "seal-english": verify,
        "seal-bilingual": verify,
    }[sys.argv[1]](sys.argv[1].removeprefix("seal-"), sys.argv[2])
