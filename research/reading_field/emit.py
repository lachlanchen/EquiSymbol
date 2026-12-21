"""All methods on all original questions. This process has no answer key."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np
import torch

from equisymbol.visual_dialogue import ink
from research.visual_dialogue import responses

from . import material, study as d, train
from .study import c, model as f

FILES = ("calls.jsonl.gz", "packets.zip", "observations.f32")


def location(scale):
    return d.STORE / ("infographics-" + scale)


def checksum(request):
    return c.digest(
        c.orjson.dumps(
            dict(
                ids=request.ids,
                planes=[
                    (x.grid, c.digest(x.values.numpy().tobytes()))
                    for x in request.planes
                ],
            )
        )
    )


def signal(raw, archive):
    value = raw.detach().cpu().contiguous().numpy()
    block = value.tobytes()
    start = archive.tell()
    archive.write(block)
    return dict(offset=start, n=len(block), digest=c.digest(block))


def order(scale, k):
    modes = f.ORDER[scale]
    j = k % len(modes)
    return modes[j:] + modes[:j]


def present(table, rows, page, hw, mode):
    if mode in ("overview", "whole"):
        return None
    box, mass, p = f.locate(rows, hw, page.size, table.get(mode), mode)
    crop = page.crop(box)
    return (
        box,
        dict(box=box, mass=mass, probability=p.tolist(), pixels=ink.visual_hash(crop)),
        crop,
    )


def stages(arm):
    if arm in ("overview", "whole"):
        return 1
    if arm in (*f.WEIGHTS, "centre"):
        return 2
    raise ValueError("Unexpected condition")


def views(arm):
    return (
        ({"overview": f.OVERVIEW, "whole": f.WHOLE}[arm],)
        if stages(arm) == 1
        else (f.OVERVIEW, f.ZOOM)
    )


def write_region(crop, z, known):
    packet = f.preserve(crop)
    key = c.digest(packet.payload)
    if key not in known:
        z.writestr(ZipInfo(key + ".eqg"), packet.payload)
        known.add(key)
    return dict(packet=key, unidentified=bool(packet.unidentified))


def record(net, proc, scale, table, item, page, archive, known, tape):
    start = d.NOW()
    q = item["question"]
    coarse = f.plane(proc, page, f.OVERVIEW)
    hw = f.shape(coarse)
    overview = f.ask(proc, q, coarse)
    ready = d.NOW()
    prefix = f.prefill(net, overview, watch=True)
    first = d.NOW()
    rows = prefix.rows
    evidence = signal(prefix.observed, tape)
    arms = {}
    reused = {}
    schedule = order(scale, item["index"])
    for arm in schedule:
        t = d.NOW()
        view = present(table, rows, page, hw, arm)
        if view is not None:
            box, visual, crop = view
            source = write_region(crop, archive, known)
            request = f.ask(proc, q, coarse, f.plane(proc, crop, f.ZOOM))
            info = visual | source
        else:
            info = None
            request = (
                overview
                if arm == "overview"
                else f.ask(proc, q, f.plane(proc, page, f.WHOLE))
            )
        key = checksum(request)
        prior = reused.get(key)
        if prior is not None:
            # Reuse only the same visual request, even in the event of two
            # indistinguishable downsampled tensors from different crops.
            old = arms[prior]["region"]
            if (
                info is None
                or old is None
                or old["box"] != info["box"]
                or old["packet"] != info["packet"]
            ):
                prior = None
        a = d.NOW()
        if prior is None:
            cached = prefix if arm == "overview" else f.prefill(net, request)
            b = d.NOW()
            result = f.answer(net, cached)
            end = d.NOW()
            ink_record = responses.archive(archive, known, result) | dict(limit=f.CAP)
            reused[key] = arm
            del cached
        else:
            ink_record = arms[prior]["output"]
            end = b = a
        when = d.NOW()
        arms[arm] = dict(
            output=ink_record,
            request=key,
            region=info,
            reused=prior,
            prefix=len(request.ids),
            grid=[f.shape(x) for x in request.planes],
            prepare_s=a - t,
            forward_s=b - a,
            write_s=end - b,
            save_s=when - end,
        )
    return dict(
        index=item["index"],
        id=item["id"],
        rgb=item["rgb"],
        encoded=item["encoded"],
        question=c.digest(q),
        hw=hw,
        order=schedule,
        rows=evidence,
        arms=arms,
        coarse_s=ready - start,
        observe_s=first - ready,
        record_s=d.NOW() - start,
    )


def accounting(rows, scale):
    tally = Counter()
    lengths = Counter()
    modes = {k: Counter() for k in f.ORDER[scale]}
    for i, row in enumerate(rows):
        assert i == row["index"] and tuple(row["order"]) == order(scale, i)
        assert set(row["arms"]) == set(row["order"])
        tally["questions"] += 1
        tally["sites"] += int(np.prod(row["hw"]))
        lengths["observe_s"] += row["observe_s"]
        lengths["coarse_s"] += row["coarse_s"]
        lengths["record_s"] += row["record_s"]
        for name, arm in row["arms"].items():
            visible = arm["output"]["record"]
            r = modes[name]
            r["requests"] += 1
            r["decisions"] += len(visible["feedback"])
            r["natural"] += int(visible["valid"])
            r["visual"] += sum(int(np.prod(g)) for g in arm["grid"])
            r["all_visual"] += sum(int(np.prod(g)) for g in arm["grid"]) + (
                int(np.prod(row["hw"])) if stages(name) == 2 else 0
            )
            r["prefix"] += arm["prefix"]
            tally["logical"] += 1
            if arm["reused"]:
                r["reused"] += 1
            else:
                tally["physical"] += 1
                r["physical"] += 1
                r["physical_prefix"] += arm["prefix"]
                r["physical_decisions"] += len(visible["feedback"])
                tally["physical_visual"] += sum(int(np.prod(g)) for g in arm["grid"])
                r["physical_visual"] += sum(int(np.prod(g)) for g in arm["grid"])
                r["physical_time_s"] += sum(
                    arm[k] for k in ("prepare_s", "forward_s", "write_s", "save_s")
                )
                if name != "whole":
                    r["physical_time_s"] += row["coarse_s"]
                if name != "whole" and name != "centre":
                    r["physical_time_s"] += row["observe_s"]
            if arm["region"] is not None:
                r["kept"] += 1
                r["opaque"] += int(arm["region"]["unidentified"])
    return dict(tally=tally, timing=lengths, arms=modes)


def run(scale, pin):
    name = d.label(scale, "emit")
    tick = d.begin(name, cuda=True)
    fit = d.read(d.label(scale, "fit"), pin)
    d.original(fit["data"])
    bound = d.bind()
    if not bound.items() <= fit["bindings"].items():
        raise ValueError("Changed after fit")
    out = location(scale)
    if out.exists():
        raise FileExistsError(out)
    state = {}
    rows = []
    known = set()
    with TemporaryDirectory(dir=d.STORE) as tmp:
        folder = Path(tmp) / "messages"
        folder.mkdir()
        with d.restore(scale, state) as (net, proc), ZipFile(
            folder / FILES[1], "x", allowZip64=True
        ) as z, (folder / FILES[2]).open("xb") as tape:
            table = f.parameters(
                c.check(train.filename(scale), fit["tables"]), scale, net.device
            )
            start = d.NOW()
            for item, raw in material.originals(fit["data"], "transfer"):
                assert item["index"] == len(rows)
                page = material.picture(raw)
                rows.append(record(net, proc, scale, table, item, page, z, known, tape))
                if len(rows) % 25 == 0:
                    print(
                        "questions",
                        len(rows),
                        "wall",
                        round(d.NOW() - start, 2),
                        "max_cuda_mib",
                        torch.cuda.max_memory_allocated() >> 20,
                        flush=True,
                    )
        assert len(rows) == d.TEST_COUNT
        stats = accounting(rows, scale)
        c.rows(folder / FILES[0], rows)
        files = {k: c.sha(folder / k) for k in FILES}
        folder.rename(out)
    print(stats["tally"], flush=True)
    d.publish(
        name,
        dict(
            fit=pin,
            data=fit["data"],
            state=state,
            **stats,
            files=files,
            distinct_packets=len(known),
        ),
        tick,
        bound,
        d.E / (d.label(scale, "fit") + ".json"),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
