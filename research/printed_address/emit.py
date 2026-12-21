"""Archive every answer before joining any validation annotation."""

from collections import defaultdict
import sys
import os
from time import perf_counter_ns
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import numpy as np
from research.visual_dialogue import common as c, responses
from research.answer_region import writer, study as old, emit as first
from research.regional_evidence import study as regional, emit as cache
from research.ink_prediction import study as original
from equisymbol.visual_dialogue import (
    answer_region as r,
    regional_evidence as e,
    print_location as m,
)
from equisymbol.visible_reply import Carrier
from radial.stream_folio import Glyph, Folio
from radial.ilm.tokens import lexicon
from . import study as s, source, record, fetch as f

PART = 48
LIMIT = 32


def weights(pin, viz):
    trained = s.read("fit", pin)
    transfer = regional.trained(viz)
    if trained["ink"] != s.INK or transfer["ink"] != s.INK:
        raise ValueError("Different writer")
    # Only the trained terminal heads. No model choice on validation.
    loaded = {}
    for k in s.WEIGHTS:
        item = trained["models"][k]
        if (
            item["updates"] != ((trained["rows"] + 31) // 32) * 14
            or len(item["epochs"]) != 14
        ):
            raise ValueError("Need terminal fit")
        file = c.check(s.weight(k), item["weights"])
        loaded[k] = e.restore(file, e.PRIMARY) if k == "patch" else m.load(file)
    loaded["vizwiz"] = e.restore(regional.weight(e.PRIMARY), e.PRIMARY)
    return trained, loaded


def region(img, coords):
    return dict(box=coords, glyph=Glyph.from_image(m.crop(img, coords)).digest)


def patch(img, v):
    sites = v >= 0
    pick = r.expand(sites, img.size)
    detail = cache.store(sites)
    detail.update(pixel=c.digest(pick.tobytes()))
    y, x = np.flatnonzero(pick.any(1)), np.flatnonzero(pick.any(0))
    if not len(y):
        return dict(**detail, box=None, glyph=None)
    box = [int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1]
    cut = m.crop(img, box).convert("RGBA")
    data = np.array(cut)
    data[~pick[box[1] : box[3], box[0] : box[2]]] = 0
    glyph = Glyph(cut.width, cut.height, data.tobytes())
    return dict(**detail, box=box, glyph=glyph.digest)


def locate(loaded, fixed, img, obs, hw):
    start = perf_counter_ns()
    prepared = e.prepare(obs, hw)
    times = dict(prepare=perf_counter_ns() - start)
    raw, allregions = {}, {}
    for arm in m.RULES:
        t = perf_counter_ns()
        v = m.raw(loaded[arm], prepared, hw)
        selection = m.locate(v, hw, img.size)
        times[arm] = perf_counter_ns() - t
        raw[arm] = cache.hexdata(v, "<f4")
        allregions[arm] = region(img, selection.box)
        allregions["peak" if arm == "distribution" else "absolute_peak"] = region(
            img, selection.peak
        )
    for arm in ("patch", "vizwiz"):
        t = perf_counter_ns()
        v = e.logit(loaded[arm], prepared, hw)
        times[arm] = perf_counter_ns() - t
        raw[arm] = cache.hexdata(v, "<f4")
        allregions[arm] = patch(img, v)
    allregions["constant"] = region(img, m.enclose(fixed, img.size))
    allregions["whole"] = region(img, [0, 0, *img.size])
    return raw, allregions, times


def name(i):
    return f"pairs-{i:05d}"


def prepare(photos, rows, i, reader, heads, constant, seen, z, data):
    src = rows[i]
    pic = source.member(photos, src)
    answers = {}
    for view in s.VIEWS:
        j = src["donor"] if view == "exchanged" else i
        t = perf_counter_ns()
        request = record.request(reader, pic, rows[j])
        u = perf_counter_ns()
        reply, obs, hw = r.scan(reader.net, request, limit=LIMIT)
        v = perf_counter_ns()
        if list(hw) != src["grid"]:
            raise ValueError("Unmatched input shape")
        raw, regions, details = locate(heads, constant, pic, obs, hw)
        cut = m.crop(pic, regions["distribution"]["box"])
        mark = Glyph.from_image(cut)
        full = Carrier.make(lexicon(), Folio((mark,)))
        done = perf_counter_ns()
        if mark.digest != regions["distribution"]["glyph"]:
            raise ValueError("Invalid returned crop")
        pin = c.digest(full.payload)
        if pin not in seen:
            z.writestr(ZipInfo(pin + ".eqg"), full.payload, compress_type=ZIP_DEFLATED)
            seen.add(pin)
        stored = responses.archive(z, seen, reply)
        tape = obs.astype("<f2", copy=False).tobytes()
        delta = dict(
            input=u - t, writing=v - u, all_heads=done - v, full=done - t, **details
        )
        answers[view] = dict(
            **stored,
            limit=LIMIT,
            question=j,
            print=rows[j]["print"],
            offset=data.tell(),
            ns=delta,
            input=first.camera(request),
            observation=c.digest(tape),
            glyph_packet=pin,
            logits=raw,
            maps=regions,
        )
        if data.write(tape) != len(tape):
            raise OSError("Short signal write")
    return dict(
        ordinal=i,
        rgb=src["rgb"],
        grid=src["grid"],
        id=src["id"],
        size=src["size"],
        views=answers,
    )


def part(photos, rows, i, reader, models, constant, address):
    stem = name(i)
    gate = s.W / (stem + ".json")
    if gate.exists():
        done = c.read(gate)
        if done["address"] != address or done["first"] != i:
            raise ValueError("Unrelated part")
        for file, d in done["files"].items():
            c.check(s.W / file, d)
        return done, True
    names = [stem + ext for ext in (".bin", ".zip", ".jsonl.gz")]
    data, zfile, ledger = (s.W / k for k in names)
    seen = set()
    with data.open("xb") as stream, ZipFile(zfile, "x") as z:
        items = []
        for j in range(i, min(len(rows), i + PART)):
            items.append(
                prepare(photos, rows, j, reader, models, constant, seen, z, stream)
            )
        stream.flush()
        os.fsync(stream.fileno())
    sha = c.rows(ledger, items)
    details = {data.name: c.sha(data), zfile.name: c.sha(zfile), ledger.name: sha}
    done = dict(
        address=address, first=i, photos=len(items), packets=len(seen), files=details
    )
    c.save(gate, done)
    return done, False


def main(pin, viz):
    begin = s.start("emit", True)
    trained, models = weights(pin, viz)
    metadata = source.roster(trained["source"])
    rows = source.data("validation", metadata)
    f.sealed(metadata["edition"], [source.ZIP])
    bound = s.bind(
        "emit",
        s.path("fit"),
        s.path("source"),
        s.R / "record.py",
        s.M / "print_location.py",
        old.R / "writer.py",
        old.R / "emit.py",
        regional.R / "emit.py",
        regional.path("fit"),
        regional.weight(e.PRIMARY),
        *(s.weight(m) for m in s.WEIGHTS),
        *old.NET,
        c.R / "responses.py",
        original.path("fit-ink"),
        original.R / "study.py",
        "equisymbol/visible_reply.py",
    )
    address = c.digest(c.orjson.dumps(bound, option=c.orjson.OPT_SORT_KEYS))
    parts, recovered, gpu = [], [], {}
    times = defaultdict(list)
    with writer.opened(gpu, s.INK) as reader, ZipFile(source.IMAGES) as z:
        for i in range(0, len(rows), PART):
            done, again = part(z, rows, i, reader, models, trained["constant"], address)
            parts.append(done)
            if again:
                recovered.append(i)
            key = name(i) + ".jsonl.gz"
            for entry in c.consume(s.W / key, done["files"][key]):
                for view, rq in entry["views"].items():
                    for tag, ns in rq["ns"].items():
                        times[tag].append(ns)
            print(
                "answered",
                i + done["photos"],
                len(rows),
                round(sum(times["full"]) * 1.0e-9, 2),
                flush=True,
            )
    timing = {k: cache.elapsed(v) for k, v in times.items()}
    s.release(
        "emit",
        begin,
        bound,
        fit=pin,
        vizwiz=viz,
        ink=s.INK,
        source=trained["source"],
        parts=parts,
        recovered=recovered,
        gpu=gpu,
        rows=len(rows),
        requests=2 * len(rows),
        timing=timing,
        masks=len(s.MODELS) * 2 * len(rows),
        identity=address,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
