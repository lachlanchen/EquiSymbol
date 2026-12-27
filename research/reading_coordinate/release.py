"""Generate from the original sources, then compare the saved pixels and addresses only."""

from zipfile import ZipFile
from time import perf_counter
from collections import defaultdict, Counter
import sys

from PIL import Image
import numpy as np
import torch
from equisymbol.reading_coordinate import Point, Count
from equisymbol.visual_dialogue.ink import visual_hash
from equisymbol.visual_dialogue.print_run import recover
from equisymbol.visual_dialogue.reading import opaque
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph
from research.whole_intervals import study as w
from research.ink_span import panels, read, weights
from research.united_reading import study as u
from research.branch_reading.release import EYES
from research.screen_glass import panels as screens, collect, seal
from . import study as a
from .study import s, g, c

PANEL = "c00f678bbdc9d857b5a554b678241f1bf09e85e292550891b828e20001557581"
SIZES = {
    ("screen", "reference"): 128,
    ("screen", "sans"): 256,
    ("screen", "ming"): 256,
    ("novels", "grid"): 728,
    ("exams", "grid"): 372,
    ("novels", "zoom"): 728,
    ("exams", "zoom"): 372,
}


def code():
    return [
        a.R / "release.py",
        a.EYE,
        "equisymbol/camera_intervals.py",
        *EYES,
        *[s.S / (k + ".py") for k in ("context", "camera", "answer", "interval")],
        *[s.R / (k + ".py") for k in ("read", "panels", "weights")],
        *[g.R / (k + ".py") for k in ("collect", "panels", "seal", "glass")],
        w.R / "study.py",
        u.R / "study.py",
        u.path("transfer"),
        s.file("panels"),
        g.receipt("panels"),
        *[a.path(k) for k in a.NEW],
    ]


def sizes():
    return {first + "/" + second: size for (first, second), size in SIZES.items()}


def zoom(image):
    return image.resize(tuple(n * 3 // 2 for n in image.size), Image.Resampling.NEAREST)


def inputs():
    spec = g.read("panels", PANEL)
    index = c.consume(screens.ROOT / "index.gz", spec["files"]["index.gz"])
    with ZipFile(
        c.check(screens.ROOT / "photos.zip", spec["files"]["photos.zip"])
    ) as photos:
        for event in collect.jobs("adapted", index):
            image = seal.image(photos, event["source"])
            yield (
                dict(
                    **event,
                    corpus="screen",
                    face=event["view"],
                    pixels=visual_hash(image),
                ),
                image,
            )
    roster = s.load("panels", w.SPLIT[0])
    events = panels.sheets(roster)
    with ZipFile(c.check(panels.PHOTOS, roster["archive"])) as z:
        for event in read.sequence(events):
            if event["view"] != "normal":
                continue
            image = panels.photo(z, event["source"])
            for view, shown in (("grid", image), ("zoom", zoom(image))):
                yield (
                    event | dict(view=view, pixels=visual_hash(shown), mode="source"),
                    shown,
                )


def models(point, count):
    basic = g.read("fit", a.GLASS)
    states = {
        key: a.load(key, pin) for key, pin in zip(a.NEW, (point, count), strict=True)
    }
    d, e = states.values()
    assert all(
        d[k] == e[k]
        for k in (
            "parent",
            "initial",
            "trainable",
            "seed",
            "parameters",
            "marks",
            "steps",
            "lines",
            "peak",
            "random",
            "witness",
        )
    )
    assert d["parent"] == a.GLASS and d["initial"] == basic["state"]
    pins = dict(
        basic=basic["previous"], glass=d["initial"], point=d["state"], count=e["state"]
    )
    assert len(set(pins.values())) == len(a.ARMS)
    return pins


def write(point, count):
    t, files = a.begin("write", *code(), gpu=True)
    pins = models(point, count)
    lang = u.read("transfer", a.START)
    start = s.energy()
    lexicon()
    nets = {}
    for key in a.ARMS:
        impl = Count if key == "count" else Point
        model = impl.restore(
            a.camera(key),
            pins[key],
            u.W / "transfer.safetensors",
            lang["state"],
            "cuda",
        )
        assert weights.footprint(model)["saved"] == lang["total"] == 85836590
        nets[key] = model
    torch.cuda.synchronize()
    tic = perf_counter()
    times = defaultdict(list)
    status = Counter()
    seen = set()
    events = []

    def store(fd):
        with ZipFile(fd, "w") as archive, torch.inference_mode():
            for i, (row, page) in enumerate(inputs()):
                record = {}
                mode = row["view"] not in ("reference", "grid")
                for j in range(4):
                    arm = a.ARMS[(i + j) % 4]
                    before = perf_counter()
                    try:
                        response = nets[arm].read(page, auto=mode)
                    except (ValueError, OverflowError, ArithmeticError) as exc:
                        descriptor = dict(
                            status="delivery",
                            error=type(exc).__name__,
                            passage=[],
                            question=[],
                            span=None,
                            eqg=None,
                            png=None,
                        )
                    else:
                        descriptor = response.record()
                        for field in ("png", "eqg"):
                            assert (
                                collect.store(
                                    archive, seen, getattr(response, field), field
                                )
                                == descriptor[field]
                            )
                    torch.cuda.synchronize()
                    elapsed = perf_counter() - before
                    status[arm + "/" + descriptor["status"]] += 1
                    times[arm + "/" + row["view"]].append(elapsed)
                    record[arm] = descriptor | dict(seconds=elapsed)
                events.append(row | dict(arms=record))
                if (i + 1) % 128 == 0:
                    print(
                        "read",
                        i + 1,
                        "x4",
                        round(perf_counter() - tic, 3),
                        "s",
                        flush=True,
                    )

    images = c.install(a.W / "images.zip", store)
    assert Counter(f"{z['corpus']}/{z['view']}" for z in events) == sizes()
    cost = s.measure(start)
    outputs = c.rows(a.W / "outputs.gz", events)
    clock = {
        k: dict(
            n=len(v),
            total=sum(v),
            median=float(np.median(v)),
            p95=float(np.quantile(v, 0.95)),
        )
        for k, v in times.items()
    }
    a.save(
        "write",
        t,
        files,
        weights=pins,
        eyes=[point, count],
        context=lang["state"],
        transfer=a.START,
        terms=lang["total"],
        images=images,
        outputs=outputs,
        screens=PANEL,
        books=w.SPLIT[0],
        n=len(events) * 4,
        sizes=sizes(),
        status=status,
        assets=len(seen),
        device=cost,
        clock=clock,
    )


def saved(record):
    return c.consume(a.W / "outputs.gz", record["outputs"])


def authenticate(page, r, archive, seen):
    if r["eqg"] is None:
        assert (
            r["png"] is None
            and r["span"] is None
            and r["status"]
            in ("no_passage", "no_question", "question_limit", "delivery")
        )
        return False
    assert r["status"] == "complete"
    eqg, png = seal.resolution(archive, seen, r)
    body = opaque(eqg)
    assert Carrier.make(lexicon(), body).payload == eqg
    from io import BytesIO

    with Image.open(BytesIO(png)) as picture:
        assert recover(picture, r["places"]) == body
    lo, h = r["span"]
    assert 0 <= lo < h <= len(r["passage"]) and 0 < h - lo == len(body.cells) <= 128
    for box, glyph in zip(r["passage"][lo:h], body.cells, strict=True):
        x, y, u, v = box
        assert (
            0 <= x < u <= page.width
            and 0 <= y < v <= page.height
            and glyph == Glyph.from_image(page.crop(box))
        )
    return True


def close(pin):
    t, bound = a.begin("seal", *code(), a.path("write"))
    data = a.load("write", pin)
    assert data["weights"] == models(*data["eyes"]) and data["sizes"] == sizes()
    lexicon()
    seen = set()
    status = Counter()
    packets = 0
    n = 0
    with ZipFile(c.check(a.W / "images.zip", data["images"])) as z:
        for (event, image), obs in zip(inputs(), saved(data), strict=True):
            assert {k: v for k, v in obs.items() if k != "arms"} == event
            assert set(obs["arms"]) == set(a.ARMS)
            for k, r in obs["arms"].items():
                assert r["seconds"] > 0
                n += 1
                status[k + "/" + r["status"]] += 1
                packets += authenticate(image, r, z, seen)
        assert (
            seen == set(z.namelist())
            and len(seen) == len(z.namelist()) == data["assets"]
        )
    assert n == data["n"] == 11360 and status == data["status"]
    a.save("seal", t, bound, n=n, packets=packets, write=pin, passed=True)


if __name__ == "__main__":
    (close if len(sys.argv) == 2 else write)(*sys.argv[1:])
