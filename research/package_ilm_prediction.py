"""Export the first registered pair and exercise the teacher-free interface.

All probes here are about information flow, never a scored reading result.
"""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
from time import perf_counter
from functools import lru_cache
import sys
import numpy as np
import torch

from radial import stream_glance_cpu as cpu_eye
from radial.stream_folio import Glyph, Folio
from radial.ilm.forecast import PredictiveReader, ROOT
from radial.ilm.language import Model, Input
from radial.ilm.context import Context
from radial.ilm.tokens import Pieces, vocabulary
from radial.ilm.predict import parser, execute
from radial.stream_ink_sheet import unpack
from research.train_ilm_prediction import authenticate, PUB
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt
from safetensors.torch import load_file
from PIL import ImageDraw, Image


PREDICT = ("effect", "detached")
END = PUB / "interface.json"
BIND = ROOT / "models.json"
EXAMPLE = PUB / "anonymous"
MODULES = (
    "radial/ilm/forecast.py",
    "radial/ilm/predict.py",
    "radial/ilm/language.py",
    "radial/ilm/tokens.py",
    "radial/ilm/context.py",
    "radial/ilm/weights.py",
    "radial/ilm/prediction.py",
    "radial/ilm/paper.py",
    "radial/stream_glance_cpu.cpp",
    "radial/stream_glance_cpu.py",
    "radial/stream_scroll.py",
    "radial/continuous_page.py",
    "tests/test_ilm_forecast.py",
    "research/package_ilm_prediction.py",
)


def signature(x):
    return sha256(x.detach().contiguous().cpu().numpy().astype("<f4").tobytes()).hexdigest()


@lru_cache(1)
def anonymous():
    # Two different colours for one stripe in the interior of an authored mark.
    # The two channels vary while their approximate luminance is maintained.
    result = []
    for red in range(220):
        colour = red, 100 - round(red * 0.299 / 0.587), 97, 255
        if colour[1] < 0:
            continue
        img = Image.new("RGBA", (32, 32), "white")
        draw = ImageDraw.Draw(img)
        draw.line([(2, 3), (25, 6), (26, 23), (9, 28), (17, 9), (13, 21)], fill="black", width=3)
        draw.rectangle((4, 10, 11, 21), fill=colour)
        result.append(Glyph.from_image(img))
    return tuple(result)


def collision(net, native, output=None):
    many = anonymous()
    a = net._sensor.planes(many)
    b = cpu_eye.planes(native.reader.eye.library, many)
    groups = {}
    for i, (t, u) in enumerate(zip(a, b, strict=True)):
        k = t.tobytes(), u.tobytes()
        groups.setdefault(k, []).append(i)
    pairs = [(w[-1] - w[0], w[0], w[-1]) for w in groups.values() if len(w) >= 2]
    assert pairs
    _, i, j = max(pairs)
    assert i != j and np.array_equal(a[i], a[j]) and np.array_equal(b[i], b[j])
    log = []
    for n, index in enumerate((i, j)):
        sample = many[index]
        p = native.stream(sample)
        q = native.stream("Copy the mark")
        response = native.read(q.blind(), p)
        assert response.visual.cells == (sample,) and response.copy.apply(p).visual == response.visual
        assert response.projection.text is None and Folio.read(response.png()) == response.visual
        assert unpack(response.sheet()) == response.visual
        if output is not None:
            out = output / f"{n+1}.png"
            out.write_bytes(response.png())
            (output / f"original-{n+1}.png").write_bytes(image_bytes(sample))
        log.append(
            dict(
                source=sample.digest,
                returned=response.visual.cells[0].digest,
                packet=response.copy.packet.hex(),
                score=response.score,
                frame=sha256(response.png()).hexdigest(),
                origin=response.origin[0]["position"],
            )
        )
    assert log[0]["source"] != log[1]["source"] and log[0]["frame"] != log[1]["frame"]
    assert log[0]["packet"] == log[1]["packet"] and log[0]["score"] == log[1]["score"]
    return dict(
        total=len(many),
        first=i,
        second=j,
        items=log,
        lookup=sha256(a[i].tobytes()).hexdigest(),
        standalone=sha256(b[i].tobytes()).hexdigest(),
    )


def image_bytes(mark):
    from io import BytesIO

    f = BytesIO()
    mark.original().save(f, format="PNG")
    return f.getvalue()


def probes(trained, file, pin, name, output=None):
    layer = Input("trained")
    runtime = PredictiveReader(file, pin, layer=layer, mode=name)
    native = Model.load(file, pin, layer=layer)
    challenge = collision(trained, native, output)
    clean = []
    for text, question in (
        ("The ferry leaves at noon.", "When does the ferry leave?"),
        ("春天，小李从武汉乘船到上海。", "小李从哪里出发？"),
    ):
        p = layer.stream(text)
        q = layer.stream(question)
        sites = [min(10, len(p) - 1), 1, 2, 3, 4]
        assert p.visual == layer.stream(Pieces.native(vocabulary().encode(text))).visual
        item = runtime.inspect(q, p, sites, reveal=True)
        teacher = trained.predict(q, p, sites)
        assert torch.equal(teacher.values, item.prediction.values)
        altered = p
        for j in sites:
            altered = altered.replace(j, anonymous()[j])
        changed = runtime.inspect(q.blind(), altered.blind(), sites, reveal=True)
        assert torch.equal(changed.prediction.values, item.prediction.values)
        assert torch.equal(changed.erased.values, item.erased.values)
        assert not torch.equal(item.reference.values, changed.reference.values)
        assert not torch.equal(item.prediction.values, item.erased.values)
        answer = native.read(q, p)
        assert answer.visual == native.read(q.blind(), p.blind()).visual == answer.copy.apply(p).visual
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "inspect"
            args = parser().parse_args(
                [
                    "--question",
                    question,
                    "--source",
                    text,
                    "--weights",
                    str(file),
                    "--sha256",
                    pin,
                    "--at",
                    str(sites[0]),
                    "--at",
                    "1:5",
                    "--reveal",
                    "--output",
                    str(path),
                ]
            )
            report = execute(args)
            for tag, reference in (
                ("predicted", item.prediction),
                ("erased", item.erased),
                ("revealed", item.reference),
            ):
                assert report["little_endian_float32"][tag] == signature(reference.values)
            with np.load(path / "fields.npz") as stored:
                assert np.array_equal(stored["predicted"], item.prediction.values.numpy())
        clean.append(
            dict(
                source=text,
                question=question,
                sites=sites,
                positions=len(p),
                estimated=signature(item.prediction.values),
                erased=signature(item.erased.values),
                revealed=signature(item.reference.values),
                substituted=signature(changed.reference.values),
                location=answer.origin[0]["position"],
                cells=len(answer.visual),
                answer=answer.projection.text,
                original=answer.visual.fingerprint,
            )
        )
    long = layer.stream("Across the harbor, the ferry comes and goes. " * 32)
    q = layer.stream("Which boat?")
    sites = [min(1200, len(long) - 1), 845, 821, 724, 3]
    sample = runtime.inspect(q, long, sites, reveal=True)
    assert max(sample.coverage) > 1 and sample.prediction.positions == tuple(sites)
    hidden = long
    for j in sites:
        hidden = hidden.replace(j, anonymous()[0])
    other = runtime.inspect(q, hidden, sites)
    assert torch.equal(other.prediction.values, sample.prediction.values) and torch.equal(
        other.erased.values, sample.erased.values
    )
    return dict(
        keys=clean,
        collision=challenge,
        long=dict(
            length=len(long),
            visits=sample.coverage,
            windows=sample.windows,
            sites=sites,
            estimate=signature(sample.prediction.values),
            erased=signature(sample.erased.values),
        ),
    )


def main(reg, *terminals):
    start = perf_counter()
    handle = cpu()
    assert __debug__ and not END.exists() and not BIND.exists()
    models = {}
    tests = {}
    with TemporaryDirectory() as tmp:
        for tag, digest in zip(PREDICT, terminals, strict=True):
            name = tag + "-604107"
            fit = authenticate(reg, name, digest)
            trained = Context.trained(name, digest, layer=Input("trained"))
            path = Path(tmp) / (tag + ".safetensors")
            path.write_bytes(trained.package())
            weights = load_file(str(path))
            original = load_file(fit["file"])
            assert all(torch.equal(v, weights[k]) for k, v in original.items())
            assert sum(x.numel() for x in weights.values()) == 398370
            assert all(k in original or k.startswith("predict.") for k in weights)
            pin = sha(path)
            images = Path(tmp) / "anonymous"
            images.mkdir(exist_ok=True)
            tests[tag] = probes(trained, path, pin, tag, images if tag == "effect" else None)
            models[tag] = dict(
                weights=pin,
                file=path.name,
                bytes=path.stat().st_size,
                training=name,
                fit=digest,
                reader=fit["weights"],
            )
        EXAMPLE.mkdir(exist_ok=False)
        ROOT.mkdir(parents=True, exist_ok=True)
        for p in images.iterdir():
            with (EXAMPLE / p.name).open("xb") as file:
                file.write(p.read_bytes())
        for tag in PREDICT:
            path = ROOT / (tag + ".safetensors")
            with path.open("xb") as file:
                file.write((Path(tmp) / path.name).read_bytes())
            assert sha(path) == models[tag]["weights"]
    write(BIND, dict(reader=381666, predictor=16704, models=models, registration=reg))
    for tag in PREDICT:
        app = PredictiveReader.bundled(tag)
        assert app.pin == models[tag]["weights"] and app.context.mode == tag
    write(
        END,
        dict(
            models=sha(BIND),
            programs={p: sha(p) for p in MODULES},
            checks=tests,
            artifacts={p.name: sha(p) for p in EXAMPLE.iterdir()},
            cost=receipt(handle, start),
        ),
    )
    print(sha(END), sha(BIND), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
