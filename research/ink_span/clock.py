"""Time two public inference calls from raw page to both EQG and answer PNG."""

from contextlib import contextmanager
from itertools import product
from time import perf_counter
from pathlib import Path
import sys
import zipfile
from io import BytesIO
import torch
from PIL import Image
from equisymbol.visual_dialogue import reading, print_run
from . import study as s, panels, read
from .study import c

PLAN = "1a145f1f4241666e909deac26b79c936f87ae42d338d1a11333b55fbb92004d5"


def sample(data):
    pages = panels.sheets(data)

    def rank(p):
        return c.digest("clock-ink-31/" + p["id"])

    docs = []
    for name in panels.SIZES:
        part = sorted([p for p in pages if p["corpus"] == name], key=rank)
        docs.extend(part[:16])
        last = part[-1]
    assert len(docs) == 32 and len({r["id"] for r in docs}) == 32 and last not in docs
    return [
        dict(
            corpus=r["corpus"],
            i=r["i"],
            j=j,
            face=f,
            source=r["hashes"][j][f]["normal"],
        )
        for r in docs
        for j, f in product((0, 1), s.STYLES)
    ], last["hashes"][0][s.STYLES[0]]["normal"]


@contextmanager
def setup(arm, train):
    if arm == "compact":
        net = read.restore("predict", train[0], train[1], "cuda")

        def call(image):
            a = net.read(image)
            return a.eqg, a.png, a.places, a.status, None, a.record()

        yield call
    elif arm == "plane":
        from equisymbol import passage, language

        # Match the standard publisher process on the larger network.
        torch.set_float32_matmul_precision("highest")
        with language.open_model() as owner:
            assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(0)

            def call(image):
                a = passage.read(owner, image, arm="plane")
                assert a.report["writer"] == "plane"
                return (
                    a.files["answer.eqg"],
                    a.files["answer.png"],
                    a.report["boxes"],
                    a.stop,
                    a.text,
                    dict(
                        known=not a.packet.unidentified and not a.packet.corrections,
                        steps=len(a.report["feedback"]),
                        sheet=a.report["sheet"],
                        positions=a.report["positions"],
                    ),
                )

            yield call
    else:
        raise ValueError(arm)


def row_path(arm):
    return s.W / ("clock-" + arm + ".jsonl.gz")


def zip_path(arm):
    return s.W / ("clock-" + arm + ".zip")


def main(arm, digest):
    stage = "clock-" + arm
    menu = Path("ilm-passage-files.txt")
    extra = (
        [
            menu,
            *(Path(k[1:]) for k in menu.read_text().splitlines() if k.startswith("/")),
        ]
        if arm == "plane"
        else [
            s.S / ("answer.py"),
            s.S / "camera.py",
            s.S / "eye.py",
            s.S / "context.py",
            s.EYE,
        ]
    )
    from research.ink_span import lease
    admission = lease.begin if arm == "plane" else s.begin
    t, b = admission(
        stage,
        s.R / "clock.py",
        s.A / "clock.md",
        s.R / "panels.py",
        s.R / "read.py",
        s.file("vision"),
        "equisymbol/visual_dialogue/print_run.py",
        "equisymbol/visual_dialogue/reading.py",
        "research/train_stream_corpus.py",
        "research/named_drawings/study.py",
        *extra,
        gpu=True,
    )
    c.check(s.A / "clock.md", PLAN)
    record = s.load("vision", digest)
    data, students, view = read.books(
        record["roster"], record["direct"], record["predict"]
    )
    roster, warmup = sample(data)
    assert len(roster) == 128
    outputs = []
    with zipfile.ZipFile(
        c.check(panels.PHOTOS, data["archive"])
    ) as source, zipfile.ZipFile(zip_path(arm), "x") as pages:
        before = s.energy()
        tick = perf_counter()
        with setup(arm, (students, view)) as call:
            torch.cuda.synchronize()
            load = perf_counter() - tick
            photo = panels.photo(source, warmup)
            start = perf_counter()
            call(photo)
            torch.cuda.synchronize()
            warm = perf_counter() - start
            hot = s.energy()
            interval = perf_counter()
            for i, request in enumerate(roster):
                frame = panels.photo(source, request["source"])
                torch.cuda.synchronize()
                start = perf_counter()
                eqg, png, places, stop, text, extra = call(frame)
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
                if arm == "plane":
                    assert extra["sheet"] == request["source"]
                if eqg is not None:
                    io = reading.opaque(eqg)
                    with Image.open(BytesIO(png)) as orig:
                        assert io == print_run.recover(orig, places)
                    pages.writestr(zipfile.ZipInfo(f"{i}.eqg"), eqg)
                    pages.writestr(zipfile.ZipInfo(f"{i}.png"), png)
                else:
                    assert arm == "compact" and stop != "complete" and png is None
                outputs.append(
                    request
                    | dict(
                        extra=extra,
                        stop=stop,
                        places=places,
                        text=text,
                        eqg=c.digest(eqg) if eqg else None,
                        png=c.digest(png) if png else None,
                        seconds=elapsed,
                    )
                )
                if (i + 1) % 16 == 0:
                    print(
                        arm,
                        i + 1,
                        "sec",
                        round(perf_counter() - interval, 3),
                        flush=True,
                    )
            finish = perf_counter() - interval
            gpu = s.measure(hot)
            full = s.measure(before)
    files = dict(archive=c.sha(zip_path(arm)), ledger=c.rows(row_path(arm), outputs))
    s.publish(
        stage,
        t,
        b,
        arm=arm,
        vision=digest,
        files=files,
        load=load,
        warmup=warm,
        warming_image=warmup,
        times=read.cost(
            {
                k: [v["seconds"] for v in outputs if v["corpus"] == k]
                for k in panels.SIZES
            }
        ),
        warm_wall=finish,
        hot=gpu,
        full=full,
        labels_opened=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
