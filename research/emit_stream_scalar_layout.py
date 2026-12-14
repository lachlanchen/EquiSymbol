"""Isolate automatic line decisions with the physical cells and both readers fixed."""

from dataclasses import asdict
from pathlib import Path
import sys
from time import perf_counter
from tempfile import TemporaryDirectory

import cv2
import torch

from radial import stream_flow as flow
from radial.stream_page_reading import PIN as LINE
from radial.stream_scalar_layout import plan
from radial.stream_selection_base import lexicon, frozen, PIN
from radial.stream_entrance import Request, VisualDecoder
from radial.stream_scalar import letters
from research import emit_stream_scalar_cuts as scalar
from research import read_stream_flow as camera
from research.stream_runtime import job
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.stream_foreign_features import resources

HERE = "research/emit_stream_scalar_layout.py"
CODE = "radial/stream_scalar_layout.py"
PUBLIC = scalar.fit.PUBLIC / "layout"
LOCAL = scalar.fit.LOCAL / "layout"
OUT = PUBLIC / "freeze.json"
FOLDER = LOCAL / "release"
DESIGN = "2d72e3d08213e9aa3c9f7ac9f8b83f155c1d0a423b83dafdc6e366a8e530be90"
OLD = "d10a8e7e3c66869c715e9b8fb298e80fd1074278c8b7d67aff797c28a798f16c"
CHECK = "d08a219384986eeaea1c9d5fdae14c536689d01c16f5b4f6709c8b0682cd0c8d"
GRADE = "3f8769d60b152428fbf462506af0f609ed83691743df875d799697725dd3de61"
ARMS = ("own", "join", "space", "camera", "unbroken")
EDITION = camera.STYLES
prior = scalar.prev


def bind():
    if not __debug__ or sha(PUBLIC / "design.md") != DESIGN:
        raise ValueError("Use the original separate protocol")
    assert sha(scalar.FROZEN) == OLD and sha(scalar.fit.PUBLIC / "confirmation.json") == CHECK
    assert (
        sha(scalar.fit.PUBLIC / "result.json") == GRADE and sha(camera.camera.OUT) == camera.HISTORICAL
    )
    assert sha(flow.HOME / "boundary.safetensors") == LINE
    return prior.bind() | {
        str(k): sha(k)
        for k in (HERE, CODE, camera.HERE, "radial/stream_flow.py", scalar.HERE, scalar.fit.HERE)
    }


def inputs():
    _, articles, _, _, observed = scalar.verify(OLD)
    items = {r["address"]: r for r in observed}
    old = {(r["id"], r["edition"]): r for r in camera.camera.verify(camera.HISTORICAL)}
    for row in articles:
        if row["task"] != "read":
            continue
        for side in EDITION:
            k = row["camera"][side]
            v = old[row["index"], side]
            assert k["file"] == v["source"] and k["original"] == v["image"]
            h = items[k["file"]]
            assert h["source"] == v["source_fp"]
            assert len(h["digits"]) == k["cells"] == len(v["layout"]) == len(v["transcript"])
            yield row, side, h, v


def versions(model, raw, rec):
    fields = [tuple(u[:3]) for u in rec["layout"]]
    own = plan(model, raw, fields)
    around = flow.read(model, rec["transcript"], fields)
    readings = {
        route: own.apply("learned" if route == "own" else route, values=raw).value
        for route in ("own", "join", "space")
    }
    readings["camera"] = around.apply(values=raw).value
    readings["unbroken"] = readings["camera"]
    return readings, own, around


def packets(codec, model):
    pages = []
    cases = []
    calls = {}
    order = {}
    for row, side, h, meta in inputs():
        raw = letters(h["digits"])
        readings, own, around = versions(model, raw, meta)
        pages.append(
            dict(
                id=row["id"],
                lang=row["lang"],
                edition=side,
                file=h["address"],
                source=h["source"],
                own=[asdict(z) for z in own.breaks],
                camera=[asdict(z) for z in around.breaks],
                proposed=readings,
            )
        )
        for name, reading in readings.items():
            for i, q in enumerate(row["questions"]):
                parts = prior.fields("read", row["lang"], reading, q)
                prompt = Request.assemble(
                    ("".join(parts),) if name == "unbroken" else parts, codec, "hard", 48
                )
                if name == "unbroken":
                    control = prior.inputs.parallel.chat_ids(
                        prior.inputs.parallel.reading(reading, q, row["lang"]), codec, "native", 48
                    )
                    assert tuple(control[0]) == tuple(prompt.prompt.ids) and control[1] == prompt.lost
                ids = tuple(prompt.prompt.ids)
                tag = order.setdefault(ids, str(len(order)))
                calls.setdefault(tag, prompt)
                cases.append(
                    dict(
                        id=row["id"],
                        arm=side + "-" + name,
                        answer=tag,
                        number=i,
                        task="read",
                        lost=prompt.lost,
                        ids=ids,
                    )
                )
    assert len(cases) == 3440 and len(pages) == 344
    return pages, cases, dict(read=list(calls.items()))


def verify(pin):
    if sha(OUT) != pin or not pin:
        raise ValueError("Require external native receipt")
    m = read(OUT)
    assert m["native"] == PIN and m["initial"] == OLD and m["line"] == LINE and m["design"] == DESIGN
    assert bind() == m["bindings"] and m["input_check"] == CHECK and m["input_grades"] == GRADE
    assert set(m["files"]) == {"pages.jsonl.gz", "cases.jsonl.gz", "outputs.jsonl.gz", "pixels.zip"}
    assert all(sha(FOLDER / k) == v for k, v in m["files"].items())
    data = []
    for name in ("pages", "cases", "outputs"):
        path = name + ".jsonl.gz"
        data.append(list(load_rows(FOLDER / path, m["files"][path])))
        assert len(data[-1]) == m["counts"][name]
    return m, *data


def main(pin):
    begin = perf_counter()
    if pin != DESIGN or OUT.exists() or FOLDER.exists():
        raise ValueError("Only the registered joint emission")
    initial = bind()
    LOCAL.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    with job(0.8) as run, TemporaryDirectory(dir=LOCAL) as temp, torch.inference_mode():
        assert run.world == 1 and "4090" in torch.cuda.get_device_name()
        dest = Path(temp)
        codec, joint = lexicon()
        model = flow.Model.load(LINE)
        pages, cases, calls = packets(codec, model)
        print("inputs", len(cases), len(calls["read"]), perf_counter() - begin, flush=True)
        save_rows(dest / "pages.jsonl.gz", pages)
        save_rows(dest / "cases.jsonl.gz", cases)
        net, info = frozen(run.device)
        decoder = VisualDecoder(net, codec, joint.alphabet)
        outputs, clock = prior.generate(decoder, joint, calls, dest)
        save_rows(dest / "outputs.jsonl.gz", outputs)
        files = {p.name: sha(p) for p in sorted(dest.iterdir())}
        assert bind() == initial
        cost = resources(begin)
        assert (
            cost["wall_seconds"] < 10800
            and cost["allocated"] < 21 * 2**30
            and cost["cgroup_peak"] < 20 * 2**30
            and not cost["swap"]
        )
        dest.rename(FOLDER)
        write(
            OUT,
            dict(
                bindings=initial,
                native=PIN,
                backbone=info,
                initial=OLD,
                input_check=CHECK,
                input_grades=GRADE,
                line=LINE,
                design=DESIGN,
                timing=clock,
                cost=cost,
                files=files,
                counts=dict(
                    pages=len(pages),
                    cases=len(cases),
                    outputs=len(outputs),
                    parameters=sum(p.numel() for p in model.parameters()),
                ),
            ),
        )
        print(sha(OUT), clock, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
