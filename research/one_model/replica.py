"""Independent process for matching the original processor to an installed model.

Read from stdin in an empty working directory. Inputs here are public transport
checks. No benchmark file, training corpus or online service is needed.
"""

from __future__ import annotations

from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import resource
import site
import sys
from time import perf_counter


def calculation(mode, origin, pin, checkout):
    start = perf_counter()
    checkout = Path(checkout).resolve()
    origin = Path(origin).resolve()
    installed = mode == "application"
    root = Path("ilm").resolve() if installed else checkout
    assert mode in {"application", "checkout"} and sys.flags.isolated
    assert not any(Path(p).resolve().is_relative_to(checkout) for p in sys.path)
    sys.path[:0] = [str(root), site.getusersitepackages()]

    required_assets = set()

    def guard(action, args):
        if action == "open" and args and isinstance(args[0], (str, bytes)):
            f = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
            if f.is_absolute() and f.is_relative_to(root):
                name = f.relative_to(root)
                if name.parts and name.parts[0] in {"models", "evidence"}:
                    required_assets.add(str(name))
        if action == "socket.connect":
            raise RuntimeError("Unexpected network connection")
        if installed and action == "open" and args and isinstance(args[0], (str, bytes)):
            path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
            if path.is_absolute() and path.is_relative_to(checkout):
                raise RuntimeError("Unexpected access to the checkout")

    sys.addaudithook(guard)

    from PIL import Image, ImageDraw, ImageFont
    import torch
    from equisymbol import single
    from radial.ilm.tokens import vocabulary
    from radial.stream_ink_sheet import unpack
    from radial.stream_folio import Glyph

    torch.set_num_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU replay only")
    assert Path(single.__file__).resolve().is_relative_to(root)

    t = perf_counter()
    model = single.load() if installed else single.load(origin, pin)
    loaded = perf_counter() - t
    inv = model.inventory()
    assert inv["release"] == pin
    out = Path(mode)
    out.mkdir()
    picture = Image.new("L", (720, 66), 255)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", 27)
    ImageDraw.Draw(picture).text((13, 5), "The baker wore a red coat.", fill=0, font=font)
    picture.save(out / "print.png")
    shape = Image.new("RGBA", (35, 38), (255, 255, 255, 255))
    ImageDraw.Draw(shape).line(
        [(6, 26), (25, 5), (30, 30), (5, 8), (20, 27)], fill=(34, 58, 115, 255), width=3
    )
    shape.save(out / "mark.png")
    glyph = Glyph.from_image(shape)
    results = {}
    durations = {}
    images = {}
    commands = {}
    inputs = {}

    def one(name, task, *args):
        cmd = [task, *[str(a) for a in args], "--output", str(out / name)]
        commands[name] = cmd
        opts = single.parser().parse_args(cmd)
        before = perf_counter()
        result = single.run(model, opts)
        durations[name] = perf_counter() - before
        assert result["model"] == inv
        for file, digest in result["files"].items():
            assert sha256((out / name / file).read_bytes()).hexdigest() == digest
        assert json.loads((out / name / "result.json").read_bytes()) == json.loads(json.dumps(result))
        results[name] = sha256((out / name / "result.json").read_bytes()).hexdigest()
        if task == "stream":

            def cells(k):
                return tuple(
                    g for r in result[k] for g in unpack((out / name / r["sheet"]).read_bytes()).cells
                )

            original, working = cells("original"), cells("working")
            assert len(original) == len(working) == result["count"]
            images[name] = dict(
                original=result["original"], working=result["working"], boxes=result["boxes"]
            )
            return original, working
        images[name] = dict(
            answer=result["answer"],
            stop=result.get("stop"),
            status=result["status"],
            exact=result.get("exact_display"),
            spelling=result.get("hypothesis"),
            files=result["files"],
        )
        if "--pictures-only" in args:
            assert "hypothesis" not in result and "exact_display" not in result
        return result

    def check_phrase(prefix, question, text):
        vocab = vocabulary()

        def ids(v):
            return json.dumps(vocab.encode(v), separators=(",", ":"))

        stream = model.prepare(text).working.visual
        qglyph = model.prepare(question).working.visual
        assert (
            model.prepare(single.compose(model, [("tokens", ids(text))], None)).working.visual.cells
            == stream.cells
        )
        assert (
            single.compose(model, [("tokens", ids(question))], None).working.visual.cells == qglyph.cells
        )
        inputs[prefix] = dict(question=qglyph.fingerprint, source=stream.fingerprint)
        supplied = one(prefix + "-source", "stream", "--source", text, "--pictures-only")[1]
        assert supplied == stream.cells
        supplied_q = one(prefix + "-question", "stream", "--source", question, "--pictures-only")[1]
        assert supplied_q == qglyph.cells
        label = one(prefix + "-read", "read", "--question", question, "--source", text)
        coded = one(
            prefix + "-tokens", "read", "--question-tokens", ids(question), "--source-tokens", ids(text)
        )
        paper = one(
            prefix + "-sheet",
            "read",
            "--question-ink",
            out / (prefix + "-question") / "working.html",
            "--source-ink",
            out / (prefix + "-source") / "working.html",
        )
        for k in ("answer", "stop", "score"):
            assert label[k] == coded[k] == paper[k]
        one(prefix + "-cover", "complete", "--source", text, "--hide", "0", "--hide", "2")
        base = one(
            prefix + "-write", "write", "--question", question, "--source", text, "--maximum", "48"
        )
        anon = one(
            prefix + "-anon",
            "write",
            "--question",
            question,
            "--source",
            text,
            "--maximum",
            "48",
            "--pictures-only",
        )
        assert base["answer"] == anon["answer"] and base["stop"] == anon["stop"]
        if label["answer"]["cells"]:
            shown = one(
                prefix + "-carry",
                "stream",
                "--source-ink",
                out / (prefix + "-read") / "answer.html",
                "--pictures-only",
            )[0]
            assert shown == unpack((out / (prefix + "-read") / "answer.html").read_bytes()).cells

    with torch.inference_mode():
        check_phrase(
            "en", "Who has a red coat?", "The baker wore a red coat. The sailor wore a blue coat."
        )
        check_phrase("zh", "树在哪里？", "院子里有两棵树，水池旁边是草地。")
        a, w = one("page", "stream", "--source-image", out / "print.png")
        assert a and len(a) == len(w) and images["page"]["boxes"]
        one("picture", "read", "--question", "Who wore a coat?", "--source-image", out / "print.png")
        a, w = one(
            "mixed",
            "stream",
            "--source-mark",
            out / "mark.png",
            "--source",
            "红色的大衣在哪里？",
            "--pictures-only",
        )
        assert a[0] == w[0] == glyph

    namespaces = {
        k: Path(x.__file__).resolve()
        for k, x in sys.modules.items()
        if k.partition(".")[0] in {"radial", "equisymbol"} and hasattr(x, "__file__") and x.__file__
    }
    assert all(p.is_relative_to(root) for p in namespaces.values()) and "research" not in sys.modules
    paths = {k: str(p.relative_to(root)) for k, p in namespaces.items()}
    return dict(
        checks=results,
        inputs=inputs,
        inventory=inv,
        images=images,
        timings=durations,
        commands=commands,
        imports=paths,
        resources=sorted(required_assets),
        versions={
            n: importlib.metadata.version(n)
            for n in ("numpy", "Pillow", "torch", "safetensors", "cffi", "regex", "tiktoken")
        },
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        load=loaded,
        wall=perf_counter() - start,
    )


if __name__ == "__main__":
    print(json.dumps(calculation(*sys.argv[1:]), sort_keys=True, allow_nan=False))
