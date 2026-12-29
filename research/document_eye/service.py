"""Check the ordinary application on real, fixed inputs without a target join."""

from time import perf_counter
import sys
from zipfile import ZipFile
import numpy as np
import torch

from equisymbol.document_eye import pages, runtime
from . import evidence as e, grade, package, study as z, pathways as p
from .study import c, s


def cases(record, source, units, net, device, n):
    info = list(z.lines(record, e.RECORD))

    def now():
        if device == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    with ZipFile(z.file(source, "sample.zip")) as pictures, e.archive(
        record, e.BANK
    ) as bank:
        for i, row in enumerate(units[:n]):
            target = info[i]
            img = pictures.read(row["sha"])
            assert c.digest(img) == target["photo"] == row["sha"] and row["index"] == i
            q = pages.printed(row["binary"])
            started = now()
            observed = net.page(img)
            open_time = now()
            r = net.ask(q, page=observed)
            found = now()
            export = r.export()
            sent = now()
            # Reuse this precise observation. Replace only the question.
            again = net.ask(
                pages.printed(units[(i + 1) % len(units)]["binary"]), page=observed
            )
            repeated = now()
            old, digest = e.load(bank, i)
            assert digest == target["bank"] and target["question"] == row["ink"]
            same_shape = np.array_equal(old["frames"], observed.boxes)
            questions = {}
            for mode, reply in (("normal", r), ("other_q", again)):
                primary = target["emitted"][p.id_of("predict", mode, "grid")]
                read = "".join(net.labels[old["readback"][j]] for j in primary["sites"])
                same = {
                    "sites": list(reply.sites) == primary["sites"],
                    "boxes": reply.boxes == old["frames"][primary["sites"]].tolist(),
                    "fingerprint": reply.ink == primary["ink"],
                    "stop": reply.stop == primary["stop"],
                    "spelling": reply.text == read,
                }
                questions[mode] = {
                    "agree": same,
                    "rgb": reply.ink,
                    "count": len(reply.sites),
                    "stop": reply.stop,
                    "read": c.digest(reply.text),
                }
            seconds = dict(
                observe=open_time - started,
                answer=found - open_time,
                export=sent - found,
                second=repeated - sent,
                total=sent - started,
                through_readback=found - started,
            )
            yield dict(
                index=i,
                photo=row["sha"],
                seconds=seconds,
                original_bank=same_shape,
                inputs=len(observed.boxes),
                replies=questions,
                files=export.record["sha256"],
                export_bytes=sum(map(len, export.files.values())),
            )
            if (i + 1) % 16 == 0:
                print("served", device, i + 1, flush=True)


def summarize(rows):
    times = {}
    for name in rows[0]["seconds"]:
        sec = [row["seconds"][name] for row in rows]
        times[name] = dict(
            first=sec[0],
            mean=float(np.mean(sec)),
            median=float(np.median(sec)),
            p95=float(np.percentile(sec, 95)),
            total=float(sum(sec)),
        )
    same = {}
    for mode in ("normal", "other_q"):
        marks = [row["replies"][mode]["agree"] for row in rows]
        same[mode] = {key: sum(int(x[key]) for x in marks) for key in marks[0]}
        same[mode]["all"] = sum(all(x.values()) for x in marks)
    return dict(
        same=same,
        seconds=times,
        entire_bank=sum(row["original_bank"] for row in rows),
        n=len(rows),
        released_bytes=sum(row["export_bytes"] for row in rows),
    )


def main(device, seal_pin, package_pin):
    assert device in ("cpu", "cuda")
    key = "service-" + device
    t, bound = p.start(
        key,
        *package.contract(),
        z.path("package"),
        z.path("write"),
        z.path("seal"),
        z.R / "grade.py",
        z.R / "service.py",
        *e.files(),
        gpu=device == "cuda",
    )
    pack = z.read("package", package_pin)
    record, source, units = grade.open_both(seal_pin)
    assert record["models"][1] == pack["predict"]
    n = len(units) if device == "cuda" else 16
    torch.set_num_threads(1)
    power = s.energy() if device == "cuda" else None
    torch.set_float32_matmul_precision("highest")
    began = perf_counter()
    net = runtime.Reader.load(z.W, pin=pack["files"][runtime.NAME], device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    loaded = perf_counter()
    rows = list(cases(record, source, units, net, device, n))
    files = {key + ".gz": c.rows(z.W / (key + ".gz"), rows)}
    assert len(rows) == n
    stats = summarize(rows)
    print("agreement", stats["same"], flush=True)
    z.publish(
        key,
        t,
        bound,
        seal=seal_pin,
        package=package_pin,
        files=files,
        peak=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        measure=s.measure(power) if power is not None else None,
        device=device,
        load_s=loaded - began,
        **stats,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
