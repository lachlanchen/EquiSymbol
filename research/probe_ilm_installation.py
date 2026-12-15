"""Run from standard input in an empty directory in an isolated interpreter."""

import importlib
from hashlib import sha256
import json
import io
from pathlib import Path
import site
import sys
from contextlib import redirect_stdout
from dataclasses import replace

ROOT = Path(sys.argv[1]).resolve()
TREE = Path(sys.argv[2]).resolve()
INPUTS = Path(sys.argv[3]).resolve()
PACKAGE = ROOT != TREE
assert sys.flags.isolated and not Path.cwd().is_relative_to(TREE)
if PACKAGE:
    assert not ROOT.is_relative_to(TREE)
sys.path[:0] = [str(ROOT), site.getusersitepackages()]
opened = set()
violations = []


def monitor(name, values):
    if name == "open" and isinstance(values[0], str):
        f = Path(values[0]).resolve()
        if PACKAGE and f.is_relative_to(TREE):
            violations.append(str(f))
            raise RuntimeError("Off-package open")
        if f.is_relative_to(ROOT / "equisymbol"):
            opened.add(str(f.relative_to(ROOT)))
    if name == "socket.connect":
        violations.append("connect")
        raise RuntimeError("Unexpected network request")


sys.addaudithook(monitor)
import equisymbol as eq  # noqa: E402
from PIL import Image  # noqa: E402


def radial(name):
    return importlib.import_module(("equisymbol." if PACKAGE else "") + "radial." + name)


def h(data):
    return sha256(data).hexdigest()


def collect(reply):
    assert eq.Folio.read(reply.png()) == reply.visual
    return dict(
        cells=len(reply.visual),
        png=h(reply.png()),
        sheet=h(reply.sheet()),
        stop=reply.stop,
        visual=reply.visual.fingerprint,
        text=reply.projection.text,
        holes=reply.projection.holes,
        address=h(reply.copy.packet) if reply.copy else None,
    )


def book(layer):
    data = (INPUTS / "book.png").read_bytes()
    layout = layer.scan(data)
    mark = layout.stream()
    assert all(g.text is None for g in mark.cells)
    paired = tuple(layout.paired())
    assert layer.stream(data).fingerprint == mark.fingerprint
    first = mark.doc.index[0]
    with Image.open(io.BytesIO(data)) as im:
        assert all(
            im.convert("RGBA").crop(box).tobytes() == glyph.rgba
            for box, glyph in zip(first["boxes"][:4], mark.cells[:4], strict=True)
        )
    return dict(
        ink=mark.fingerprint,
        cells=len(mark),
        bands=len(mark.doc.index),
        views=len(paired),
        geometry=h(json.dumps(mark.doc.index, sort_keys=True).encode()),
    )


def check():
    # Include deliberately non-text RGBA, even under fully transparent pixels.
    mark = eq.Glyph(2, 1, bytes((197, 1, 72, 244, 128, 56, 13, 0)), text="x")
    net = eq.ILM()
    prompt = "When does the ferry leave?"
    body = "The ferry leaves at noon."
    sample = net.page(body)
    value = sample.read(prompt)
    assert value.projection.text == "noon" and net.stream(value.png()).visual == value.visual
    assert net.stream(value.sheet()).visual == value.visual
    assert net.stream(eq.Pieces.native(value.projection.tokens())).visual == value.visual
    hidden = net.read(net.stream(prompt).blind(), sample.tape.blind())
    assert hidden.copy == value.copy and hidden.projection.text is None
    mixed = net.stream("Ferry 渡", eq.Pieces.external([b"\xe5", b"\xad\x97x"]), mark, value.sheet())
    assert mixed.projection.cells[7:10] == ("字", "x", None)
    assert mixed.cells[9].rgba == mark.rgba and not any(g.text for g in mixed.cells)
    assert net.stream(mixed.visual.framed()).cells == mixed.cells
    changed = sample.replace(20, mark)
    assert changed.tape.projection.holes == (20,) and changed.tape.cells[20].rgba == mark.rgba
    try:
        value.copy.apply(changed.tape)
    except ValueError:
        pass
    else:
        raise AssertionError("Stale pointer")
    packet = bytearray(value.copy.packet)
    packet[0] ^= 1
    repaired = replace(value.copy, packet=bytes(packet)).apply(sample.tape)
    assert repaired.visual == value.visual and repaired.corrections

    # Custom visual reader, seeing neither labels nor offsets.
    def first(question, source, mode):
        assert not any(g.text for g in (*question.cells, *source))
        return 0, 1, 0.0

    plain = eq.ILM(reader=eq.SpanHead(first)).read("?", net.stream(mark, body))
    external = eq.TokenBridge(tuple(bytes((j,)) for j in range(256)), lambda x: x.encode())
    typed = net.stream("水  Water")
    assert net.stream(external.pieces(external.project(typed))).fingerprint == typed.fingerprint
    assert external.project(plain) is None
    assert plain.visual.cells[0].rgba == mark.rgba and plain.projection.text is None
    out = dict(
        ferry=collect(value),
        custom=collect(plain),
        mixed=mixed.fingerprint,
        protected=bool(repaired.corrections),
        unknown=collect(net.read(prompt, mark)),
        shape=eq.ILM(press="shape").stream("River 川").fingerprint,
        editions={k: collect(eq.ILM(edition=k).read(prompt, body)) for k in ("original", "more")},
    )
    out["book"] = book(net.input)
    out["dense"] = book(eq.DenseInput(press="trained"))
    assert "torch" not in sys.modules and "transformers" not in sys.modules
    out["torch_on_read"] = False
    import torch

    torch.set_num_threads(1)
    sites = (20, 21, 22, 23)
    blind = changed.inspect(prompt, sites)
    original = sample.inspect(prompt, sites, reveal=True)
    assert blind.reference is None and original.reference is not None
    assert torch.equal(blind.prediction.values, original.prediction.values)
    assert torch.equal(blind.erased.values, original.erased.values)
    assert original.difference.shape == (4, 64) and torch.isfinite(original.difference).all()
    out["predicted"] = h(original.prediction.values.numpy().tobytes())
    out["revealed"] = h(original.reference.values.numpy().tobytes())
    out["control"] = h(
        eq.PredictiveReader.bundled("detached")
        .inspect(prompt, body, sites)
        .prediction.values.numpy()
        .tobytes()
    )
    out["changed_at_mask"] = 0
    out["free"] = {}
    out["span"] = {}
    # Compare the portable writer against the untouched training release.
    control = net if PACKAGE else radial("ilm.language").Model(layer=net.input)
    for tag, q, x in [
        ("ferry", prompt, body),
        ("river", "河水流向哪里？", "这条河向东流入大海。"),
        ("mixed", "What flows east?", "河水 flows east. The boat goes north."),
    ]:
        ink = control.write(q, x, project=False)
        if tag == "ferry":
            assert "stamps" not in control.pen.__dict__
        full = control.write(q, x)
        assert ink.visual == full.visual and ink.projection.text is None
        assert full.visual and full.visual == net.stream(full.png()).visual
        out["free"][tag] = collect(full)
        out["span"][tag] = collect(net.read(q, x))
    assert "transformers" not in sys.modules
    if PACKAGE:
        assert not any(k == "radial" or k.startswith("radial.") for k in sys.modules)
    for name, module in list(sys.modules.items()):
        if name == "equisymbol" or name.startswith("equisymbol."):
            assert Path(module.__file__).resolve().is_relative_to(ROOT)
    return out


def command(module, *args):
    sys.argv = ["equisymbol." + module, *map(str, args)]
    tool = importlib.import_module(sys.argv[0])
    with redirect_stdout(io.StringIO()):
        tool.main()


def training():
    course = INPUTS / "examples.jsonl"

    def run(label, *more):
        command(
            "train",
            course,
            "--output",
            label,
            "--batch",
            2,
            "--epochs",
            2,
            "--every",
            2,
            "--press",
            "trained",
            *more,
        )
        file = (Path(label) / "status.json").read_bytes()
        return json.loads(file), h(file)

    a, _ = run("full")
    b, anchor = run("resume", "--until", 1)
    assert not b["complete"]
    c, _ = run("resume", "--resume", anchor)
    assert c["complete"] and c["weights"] == a["weights"]
    file = Path("full/reader.safetensors")
    assert file.read_bytes() == Path("resume/reader.safetensors").read_bytes()
    model = eq.ILM.load(file, a["weights"])
    q = "Who moored the ferry?"
    p = "Nell moored the ferry."
    r = model.read(q, p)
    inspection = model.inspect(q, p, [2])
    assert inspection.difference.shape == (1, 64) and model.predictor.pin == a["weights"]
    common = ["--question", q, "--source", p]
    command(
        "__main__", "read", *common, "--weights", file, "--sha256", a["weights"], "--output", "quote"
    )
    assert (Path("quote") / "answer.png").read_bytes() == r.png()
    command("__main__", "write", *common, "--pictures-only", "--output", "written")
    written = json.loads(Path("written/answer.json").read_bytes())
    assert "projection" not in written and (Path("written") / "answer.png").is_file()
    command(
        "predict", *common, "--weights", file, "--sha256", a["weights"], "--at", "2", "--output", "test"
    )
    measured = json.loads(Path("test/inspection.json").read_bytes())
    assert measured["model"] == a["weights"] and measured["positions"] == [2]
    return dict(
        data=h(course.read_bytes()),
        weights=a["weights"],
        resumed=c["weights"],
        updates=a["config"]["steps"],
        served=collect(r),
        written=written["visual"],
        predicted=measured["little_endian_float32"],
    )


if __name__ == "__main__":
    data = check()
    if PACKAGE:
        data["training"] = training()
    assert not violations
    data["opened"] = sorted(opened)
    print(json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False))
