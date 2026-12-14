"""Check the logged pathway from glyphs to new drawings and back, on two authored passages."""

from __future__ import annotations
from base64 import b64encode
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import json
import os
import subprocess
import sys

import torch

from radial import write_cursive as app, stream_cursive_desk as pen
from radial import stream_thumbnail as scale
from radial.stream_folio import Folio, png
from radial.stream_ink_sheet import unpack, sheet
from radial.stream_token_marks import vocabulary, partner_bytes
from research.verify_stream_excerpt import colour
from research import read_stream_cursive as dual, compare_stream_replies as grades
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

PLAN = "bce80cebdd1b311994d4932b71ae306a3f31f1abcf6a45e6f3f40344b6a7de92"
PUBLIC = pen.DOC / "interface"
CASES = {
    "zh": (
        "谁把第一张照片放进了相册？",
        "林老师在湖边拍了三张照片。回到学校以后，小周把第一张照片放进了相册，小李把另外两张贴在墙上。",
        "小周",
        "小李",
    ),
    "en": (
        "Who put the first photograph in the album?",
        "Ana took three photographs by the lake. Back at school, Tom put the first photograph in the album and Lee pinned the other two on the wall.",
        "Tom",
        "Lee",
    ),
}
CODE = (
    "radial/write_cursive.py",
    "radial/write_glyphs.py",
    "radial/stream_cursive.py",
    "radial/stream_cursive_desk.py",
    "radial/stream_written_page.py",
    "radial/stream_visible_steps.py",
    "radial/stream_token_marks.py",
    "radial/glyph_input.py",
    "radial/stream_thumbnail.cpp",
    "radial/stream_thumbnail.py",
    "radial/stream_auto_input.py",
    "radial/stream_ink_sheet.py",
    "radial/desk/excerpt.js",
    "research/verify_stream_excerpt.py",
    "research/verify_write_cursive.py",
)


def authenticate(arm, fit, score):
    if not __debug__ or sha(PUBLIC / "plan.md") != PLAN or sha(grades.result("reciprocal")) != score:
        raise ValueError("Need the complete autonomous study")
    digest = read(grades.result("reciprocal"))["bindings"]["pins"][arm]
    if sha(dual.target(arm)) != digest:
        raise ValueError("Readout changed")
    release = read(dual.target(arm))["bindings"]["predictions"]
    assert sha(dual.raw.freeze(arm)) == release and read(dual.raw.freeze(arm))["bind"]["fit"] == fit
    _, item = pen.release(arm, fit)
    return dict(
        arm=arm,
        fit=fit,
        weights=item["selected"]["weights"],
        plan=PLAN,
        score=score,
        reading=digest,
        predictions=release,
        code={k: sha(k) for k in CODE},
    )


def protect(*args, **kw):
    raise AssertionError("Used a name or a second model in a pure optical invocation")


def check_values(dest):
    row = read(dest / "answer.json")
    for k, h in row["files"].items():
        assert sha(dest / k) == h
    pages = sorted(dest.glob("answer-*.png"))
    if row["glyphs"]:
        answer = unpack((dest / "answer.html").read_bytes())
        assert Folio.join([v.read_bytes() for v in pages]) == answer
    else:
        assert not pages and not (dest / "answer.html").exists()
        answer = Folio(())
    assert answer.fingerprint == row["sha256"] and len(answer) == row["glyphs"]
    bounds = read(dest / "boundaries.json")
    assert app.paper.boundary(app.paper.reenter(answer, bounds)) == bounds
    result = row["readout"]
    if result is not None:
        cells = result["predictions"]["names"]
        assert len(cells) == len(answer)
        n = 0
        for item in result["parts"]:
            if "cell" in item:
                assert item["cell"] == n
                n += 1
            else:
                assert vocabulary().decode(item["native"]) == item["text"]
                assert "".join(cells[n : n + len(item["text"])]) == item["text"]
                assert b"".join(partner_bytes().words[i] for i in item["qwen"]) == item["text"].encode()
                n += len(item["text"])
        assert n == len(answer)
    return row, answer, bounds["events"]


def intervention(page, first, answer, events, send, folder):
    if not events or events[0] in ("lookup", "field"):
        return dict(status="no initial picture")
    event = events[0]
    n = 1 if event == "stamp" else event
    initial = answer.take(range(n))
    printout = folder / "initial.html"
    printout.write_bytes(sheet(initial))
    bounds = folder / "first.json"
    write(bounds, dict(format="ink-events/1", events=[event]))
    if event == "stamp":
        keep = torch.tensor(list(app.paper.read_bytes(initial.cells[0])), dtype=torch.float32).reshape(
            1, 256
        )
    else:
        keep = torch.stack([torch.as_tensor(scale.slow(c)).float() for c in initial.cells])
    expected = torch.stack([keep[0], keep.sum(0) / n, keep[-1]]) / 255
    before, continuation, other = send(
        "resume", page + ["--prefix-stream", printout, "--boundaries", bounds], check=(expected, n)
    )
    suffix = Folio(answer.cells[n:])
    identical = continuation == suffix and other == events[1:] and before["end"] == first["end"]
    glyph = app.paper.Glyph.from_image(colour())
    path = folder / "crossover.png"
    path.write_bytes(png(glyph.original()))
    wire = torch.as_tensor(scale.slow(glyph)).float().expand(3, -1) / 255
    altered, reply, changed = send("altered", page + ["--prefix-glyph", path], check=(wire, 1))
    assert not torch.equal(expected, wire)
    return dict(
        status="compared",
        initial=event,
        resumed=before["end"],
        uninterrupted=identical,
        suffix=continuation.fingerprint,
        alternate=reply.fingerprint,
        changes_suffix=continuation != reply,
        changes_stop=before["end"] != altered["end"],
        changes_events=other != changed,
        original_history=sha256(expected.contiguous().numpy().tobytes()).hexdigest(),
        edited_history=sha256(wire.contiguous().numpy().tobytes()).hexdigest(),
    )


def experiment(lang, folder, arm, fit, *, dry=False):
    q, p, a, b = CASES[lang]
    assert a in p and b in p and "\ufffd" not in p
    other = p.replace(a, "\ufffd").replace(b, a).replace("\ufffd", b)
    assert other != p
    assert a in other and b in other
    assert all(x in Path("radial/desk/excerpt.js").read_text() for x in (q, p))
    folder.mkdir()
    calls = {}

    def send(name, parts, *, check=None, closed=False, unprojected=False, cold=False):
        dest = folder / name
        opts = ["--arm", arm, "--fit", fit, "--output", dest, "--limit", 47 if check else 48, *parts]
        if not (closed or unprojected):
            opts += ["--read", "--packet", "--qwen-output"]
        opts = list(map(str, opts))
        tick = perf_counter()
        hits = []
        with ExitStack() as stack:
            if closed:
                for key in ("lexicon", "vocabulary", "partner_bytes"):
                    stack.enter_context(patch.object(app, key, protect))
                stack.enter_context(patch.object(app.Surface, "symbols", property(protect)))
                stack.enter_context(patch.object(app.Writer, "read", protect))
                stack.enter_context(patch.object(app.paper.visual.Interpreter, "load", protect))
            if check is not None:
                ink, n = check
                real = pen.w.sampling.predict

                def trace(*args, prefix, **kwargs):
                    assert prefix.ink.shape == (1, 1, 3, 256) and torch.equal(
                        prefix.ink[0, 0].cpu(), ink
                    )
                    assert prefix.width.item() == n and prefix.event.item() == pen.w.pen.INK
                    hits.append(True)
                    return real(*args, prefix=prefix, **kwargs)

                stack.enter_context(patch.object(pen.w.sampling, "predict", trace))
            if cold and not dry:
                output = json.loads(
                    subprocess.check_output([sys.executable, "-m", "radial.write_cursive", *opts])
                )
            else:
                output = app.run(app.parse(opts))
        time = perf_counter() - tick
        row, page, events = check_values(dest)
        assert (hits == [True]) == (check is not None)
        assert row["arm"] == arm and row["fit"] == fit
        assert (row["readout"] is None) == (closed or unprojected)
        assert all(output[k] == row[k] for k in ("sha256", "glyphs", "lookup", "end"))
        calls[name] = dict(
            terminal=row["end"],
            digest=sha(dest / "answer.json"),
            answer=row["sha256"],
            actions=len(row["events"]),
            cells=len(page),
            output=sha(dest / "answer.html") if len(page) else None,
            size=sum(p.stat().st_size for p in dest.iterdir()),
            elapsed=time,
            times=row["seconds"],
            closed=closed,
        )
        return row, page, events

    page = ["--question", q, "--source", p]
    first, answer, bounds = send("intact", page, cold=True)
    switched, s_answer, _ = send("switched", ["--question", q, "--source", other], cold=True)

    def original(tag):
        return unpack((folder / "intact" / (tag + ".html")).read_bytes())

    assert original("question").fingerprint == switched["input"][0]["visual"]
    assert original("source").fingerprint != switched["source"][0]["visual"]

    def mirror(tag, data, **opts):
        r, f, j = send(tag, data, **opts)
        assert all(r[k] == first[k] for k in ("end", "layout", "weights", "lookup", "events", "sha256"))
        assert f == answer and j == bounds
        if r["readout"] is not None:
            assert first["readout"] == r["readout"]
        for k in ("question", "source"):
            assert unpack((folder / tag / (k + ".html")).read_bytes()) == original(k)

    for typ in ("tokens", "bytes", "qwen"):
        args = []
        for key, words in (("question", q), ("source", p)):
            filename = folder / (key + "-" + typ + ".json")
            if typ == "bytes":
                code = [b64encode(bytes([i])).decode() for i in words.encode()]
            else:
                code = (vocabulary() if typ == "tokens" else partner_bytes()).encode(words)
            write(filename, code)
            args.extend(["--" + key + "-" + typ, filename])
        mirror(typ, args)
    for fmt in ("eqg", "html", "frame"):
        args = []
        for item in ("question", "source"):
            if fmt == "frame":
                for k, blob in enumerate(original(item).pages()):
                    name = folder / (item + f"-{k}.png")
                    name.write_bytes(blob)
                    args.extend(["--" + item + "-frame", name])
            else:
                args.extend(["--" + item + "-stream", folder / "intact" / (item + "." + fmt)])
        mirror(fmt, args, closed=fmt == "frame")
    sh, shaped, _ = send("shaped", [*page, "--print-mode", "shape"])
    prefix = intervention(page, first, answer, bounds, send, folder)
    if not dry:
        photo = folder / "scan.png"
        photo.write_bytes(png(original("source").canvas(columns=24, side=32)))
        scan, _, _ = send("photograph", ["--question", q, "--source-image", photo], cold=True)
        assert scan["source"][0]["kind"] in ("image", "whole", "run")
    return dict(
        calls=calls,
        prefix=prefix,
        shape_equal=answer == shaped,
        changed=answer != s_answer,
        exact=dict(
            intact=first["end"] == "eos" and first["readout"]["text"] == a,
            switched=switched["end"] == "eos" and switched["readout"]["text"] == b,
        ),
        reply=first["readout"]["text"],
        exchanged=switched["readout"]["text"],
        ordered_pairs=[a, b],
        status=[first["end"], switched["end"]],
    )


def main(arm, fit, score):
    tic = perf_counter()
    cg = cpu()
    assert len(os.sched_getaffinity(0)) == 1
    bindings = authenticate(arm, fit, score)
    dest = PUBLIC / arm
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=PUBLIC) as tmp:
        output = Path(tmp) / "release"
        output.mkdir()
        ledgers = {}
        for language in CASES:
            root = Path(tmp) / language
            values = experiment(language, root, arm, fit)
            ledgers[language] = values
            for condition in ("intact", "switched"):
                files = root / condition
                path = output / language / condition
                path.mkdir(parents=True)
                for f in sorted(files.iterdir()):
                    # Only authored demonstrations and returned marks. All weights, token
                    # details and third-party source data stay out of the public examples.
                    if (f.name.startswith("answer-") and f.suffix == ".png") or f.name in (
                        "answer.json",
                        "answer.html",
                        "boundaries.json",
                        "question.html",
                        "source.html",
                    ):
                        (path / f.name).write_bytes(f.read_bytes())
        assert bindings == authenticate(arm, fit, score)
        cost = receipt(cg, tic)
        assert cost["seconds"] < 5400 and not cost["swap_bytes"]
        public = {str(f.relative_to(output)): sha(f) for f in sorted(output.rglob("*")) if f.is_file()}
        write(output / "replay.json", dict(bindings=bindings, results=ledgers, files=public, cost=cost))
        output.rename(dest)
    print(sha(dest / "replay.json"), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
