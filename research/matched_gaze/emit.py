"""Hold the page fixed. Intervene only on which region reaches the second reading."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from equisymbol.visual_dialogue import ink
from research.reading_field import study as d, material, emit as fixed
from research.reading_field.study import model as f, c
from research.optimal_view import bench
from research.visual_dialogue import responses
from . import series as s


def make(proc, image, coarse, question, region):
    part = image.crop(region["box"])
    pixels = ink.visual_hash(part)
    assert pixels == region["pixels"]
    return f.ask(proc, question, coarse, f.plane(proc, part, f.ZOOM))


def copy_output(previous, z, known, output):
    for key in ("packet", "marks"):
        sha = output[key]
        name = sha + ".eqg"
        payload = previous.read(name)
        if c.digest(payload) != sha:
            raise ValueError("Damaged prior output")
        if sha not in known:
            info = ZipInfo(name)
            info.compress_type = ZIP_DEFLATED
            z.writestr(info, payload)
            known.add(sha)


def key(region, request):
    return tuple(region["box"]), region["pixels"], region["packet"], request


def predict(item, donor, net, proc, page, complete, previous, z, known):
    i = item["index"]
    q = item["question"]
    t = d.NOW()
    coarse = f.plane(proc, page, f.OVERVIEW)
    arms = {}
    seen = {}
    for m in s.MODES:
        own = complete[i][m]
        a = own["region"]
        true = fixed.checksum(make(proc, page, coarse, q, a))
        if true != own["request"]:
            raise ValueError("Intact input changed")
        source = complete[donor][m]["region"]
        request = make(proc, page, coarse, q, source)
        change = fixed.checksum(request)
        identity = key(source, change)
        reuse = None
        start = d.NOW()
        if identity == key(a, true):
            output = own["output"]
            copy_output(previous[m], z, known, output)
            reuse = "intact"
        elif identity in seen:
            reuse = seen[identity]
            output = arms[reuse]["output"]
        else:
            result = f.answer(net, f.prefill(net, request))
            output = responses.archive(z, known, result) | dict(limit=f.CAP)
        seen[identity] = m
        arms[m] = dict(
            output=output,
            request=change,
            own=true,
            reuse=reuse,
            prefix=len(request.ids),
            grid=[f.shape(x) for x in request.planes],
            box=source["box"],
            crop=source["packet"],
            write_s=d.NOW() - start,
        )
    return dict(
        index=i,
        id=item["id"],
        donor=donor,
        rgb=item["rgb"],
        question=c.digest(q),
        wall_s=d.NOW() - t,
        arms=arms,
    )


def collect(verified, plan, proof):
    t = s.begin("emit")
    c.check(s.OUT / "protocol.md", plan)
    c.check(s.OUT / "proof.json", proof)
    if s.PRIVATE.exists():
        raise FileExistsError(s.PRIVATE)
    pins = s.bind()
    link, inputs, complete, sigma = s.original(verified)
    rows = []
    meta = {}
    known = set()
    tally = Counter()
    with TemporaryDirectory(dir=d.STORE) as area:
        folder = Path(area) / "frozen"
        folder.mkdir(mode=0o700)
        data = link["data"]
        with ExitStack() as stack:
            previous = {
                "field": stack.enter_context(
                    ZipFile(fixed.location("8b") / fixed.FILES[1])
                ),
                "variable": stack.enter_context(
                    ZipFile(bench.LOCATION / bench.FILES[1])
                ),
            }
            z = stack.enter_context(ZipFile(folder / s.FILES[1], "x", allowZip64=True))
            net, proc = stack.enter_context(d.restore("8b", meta))
            start = d.NOW()
            for i, ((item, raw), expected) in enumerate(
                zip(material.originals(data, "transfer"), inputs, strict=True)
            ):
                j = sigma[i]
                assert i == len(rows) and item == expected
                assert inputs[j]["rgb"] == item["rgb"]
                row = predict(
                    item,
                    j,
                    net,
                    proc,
                    material.picture(raw),
                    complete,
                    previous,
                    z,
                    known,
                )
                rows.append(row)
                for mode, r in row["arms"].items():
                    tally[mode + "-" + (r["reuse"] or "computed")] += 1
                if (i + 1) % 25 == 0 or i == 0:
                    print(
                        "questions",
                        i + 1,
                        "wall",
                        round(d.NOW() - start, 3),
                        flush=True,
                    )
        assert len(rows) == d.TEST_COUNT and sum(tally.values()) == len(rows) * 2
        c.rows(folder / s.FILES[0], rows)
        files = {k: c.sha(folder / k) for k in s.FILES}
        c.verify(pins)
        folder.rename(s.PRIVATE)
    s.publish(
        "emit",
        t,
        pins,
        dict(
            verified=verified,
            data=data,
            state=meta,
            tally=dict(tally),
            files=files,
            streams=len(known),
            rows=len(rows),
            order=c.digest(c.orjson.dumps(sigma)),
        ),
    )


if __name__ == "__main__":
    collect(*sys.argv[1:])
