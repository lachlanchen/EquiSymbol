"""Verify the public glyph-state contract on every earlier authored photograph question."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from hashlib import sha256
import subprocess
import sys
import json

import numpy as np
import torch
from radial.ilm.language import Input, Model, Lens, Pieces
from radial.ilm.writing import FIT
from radial.ilm.context import Context, FIRST
from radial.stream_folio import Glyph, Folio
from radial.stream_ink_sheet import unpack
from radial.stream_scroll import Address
from research.verify_write_cursive import CASES
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

ROOT = Path("evidence/stream-v1")
HERE = ROOT / "ilm"
BEFORE = ROOT / "page-encoder/writing/whole-ink/interface/examples"
PREVIOUS = "e372c254ce245e993a57caadbf7c529992b6b7b3f888b65c2cb6e1dbb6ccace4"
FILES = [
    "research/check_ilm_interface.py",
    "radial/ilm/__main__.py",
    "radial/ilm/language.py",
    "radial/ilm/writing.py",
    "radial/ilm/context.py",
    "radial/ilm/prediction.py",
    "radial/continuous_page.py",
    "radial/stream_scroll_input.py",
    "radial/stream_scroll.py",
    "radial/stream_folio.py",
    "radial/stream_whole_ink_desk.py",
    "radial/stream_glance_cpu.py",
    "radial/stream_glance_reader.py",
    "research/verify_write_cursive.py",
    "radial/page_photograph.py",
    "docs/bilingual.html",
    "models/glyph-stream/bytes.json",
]


def load_forms(layer, name, raw, data):
    b = raw.encode()
    tokens = Lens((raw,))
    paths = {
        "text": raw,
        "utf8": Pieces.external([bytes([i]) for i in b]),
        "native": Pieces.native(tokens.tokens()),
        "qwen": Pieces.partner(tokens.tokens("qwen")),
    }
    pages = {k: layer.stream(v) for k, v in paths.items()}
    anon = layer.stream(data)
    assert anon.projection.text is None
    assert all(d.cells == anon.cells and d.projection.text == raw for d in pages.values())
    return (
        pages,
        anon,
        dict(
            field=name,
            pictures=anon.fingerprint,
            glyphs=len(anon),
            bytes=len(b),
            native=len(paths["native"].boundary) - 1,
            qwen=len(paths["qwen"].boundary) - 1,
        ),
    )


def run(root, path, task):
    args = [
        sys.executable,
        "-m",
        "radial.ilm",
        task,
        "--question-stream",
        str(path / "question.html"),
        "--source-stream",
        str(path / "source.html"),
        "--output",
        str(root),
    ]
    start = perf_counter()
    x = subprocess.run(args, capture_output=True, timeout=150)
    if x.returncode:
        raise RuntimeError(x.stderr.decode())
    wall = perf_counter() - start
    a = json.loads(x.stdout)
    assert read(root / "answer.json") == a
    for file, digest in a["files"].items():
        assert sha(root / file) == digest
    out = unpack((root / "answer.html").read_bytes())
    assert out == Folio.read((root / "answer.png").read_bytes()) and a["visual"] == out.fingerprint
    return (
        a,
        out,
        dict(wall=wall, load=a["seconds"]["load_and_predict"], files=a["files"], stop=a["stop"]),
    )


def stamp(j):
    return Glyph(2, 1, bytes([177, 2, j, 0, 220, 30, j, 230]), text="X")


def replace_all(tape, sites):
    for j in sites:
        tape = tape.replace(j, stamp(j))
    return tape


def changed(ctx, q, p):
    masked = tuple(range(min(8, len(p))))
    x = ctx.predict(q, p, masked)
    y = ctx.predict(q, replace_all(p, masked), masked)
    erased = ctx.predict(q, p, masked, erased=True)
    t = ctx.encode(q, p, teacher=True)
    a = t.values[list(masked)]
    assert torch.equal(x.values, y.values)
    assert torch.equal(
        t.values,
        ctx.encode(q, p, kind="whole", teacher=True).values
        - ctx.encode(q, p, kind="erased", teacher=True).values,
    )
    return dict(
        positions=list(masked),
        prediction=sha256(x.values.cpu().numpy().tobytes()).hexdigest(),
        max_ink_leak=float((x.values - y.values).abs().max()),
        true_minus_erased_l2=torch.linalg.vector_norm(a, dim=-1).tolist(),
        prediction_minus_erased_l2=torch.linalg.vector_norm(x.values - erased.values, dim=-1).tolist(),
        prediction_target_cosine=torch.nn.functional.cosine_similarity(x.values, a, dim=-1).tolist(),
    )


def location(root, tape, reply):
    packet = (root / "address.bin").read_bytes()
    assert packet == reply.copy.packet
    address, weight = Address.receive(packet)
    assert not any(weight)
    i = address.left
    assert tuple(tape.cells[i : i + address.length]) == reply.visual.cells
    assert reply.origin[0]["position"] == i
    error = np.zeros(640, np.uint8)
    for start, n in zip([0, 128, 256, 384], [31, 31, 31, 63], strict=True):
        error[start : start + n] = 1
    noisy = (np.packbits(error) ^ np.frombuffer(packet, np.uint8)).tobytes()
    accepted = replace(reply.copy, packet=noisy).apply(tape)
    assert (
        accepted.corrections == (31, 31, 31, 63)
        and accepted.visual == reply.visual
        and accepted.copy == reply.copy
    )
    intervention = replace_all(tape, [i])
    assert address.cells(intervention.cells).cells[0] == stamp(i).anonymous()
    try:
        reply.copy.apply(intervention)
    except ValueError as e:
        assert "different page" in str(e)
    else:
        raise ArithmeticError("Accepted a stale message")
    return dict(left=i, right=address.right, corrected=accepted.corrections, refuses_stale=True)


def case(folder, key, expected, net, ctx, q, s):
    path = BEFORE / key / "bare"
    earlier = read(path / "answer.json")
    assert earlier["fit"] == FIT
    files = {k: sha(path / k) for k in ("question.html", "source.html", "answer.html", "answer.json")}
    assert all(files[k] == earlier["files"][k] for k in ("question.html", "source.html", "answer.html"))
    questions, iq, qr = load_forms(net.input, "question", q, (path / "question.html").read_bytes())
    pages, ip, pr = load_forms(net.input, "source", s, (path / "source.html").read_bytes())
    wanted = unpack((path / "answer.html").read_bytes())
    quoted = [net.read(questions[k], pages[k]) for k in questions]
    selected = quoted[0]
    assert all(
        t.copy == selected.copy and t.visual == selected.visual and t.projection == selected.projection
        for t in quoted
    )
    labelled = net.write(questions["text"], pages["text"])
    anon = net.write(iq, ip, project=False)
    assert anon.projection.text is None
    for z in [labelled, anon]:
        assert z.visual == wanted and z.stop == earlier["end"] and z.trace["events"] == earlier["events"]
    out = folder / key
    rc, found, r = run(out / "read", path, "read")
    assert found == selected.visual and rc["projection"]["text"] is None
    r.update(location(out / "read", pages["text"], selected))
    r.update(original_text=selected.projection.text, exact=selected.projection.text == expected)
    wc, written, w = run(out / "write", path, "write")
    assert (
        written == wanted and wc["trace"]["events"] == earlier["events"] and wc["stop"] == earlier["end"]
    )
    w.update(
        original_text=labelled.projection.text,
        exact=labelled.projection.text == expected,
        visible=len(labelled.visual),
        lifted=sum(v["action"] == "lift" for v in labelled.origin),
        drawn=sum(v["action"] == "draw" for v in labelled.origin),
        events=len(earlier["events"]),
    )
    print(key, r["original_text"], w["original_text"], flush=True)
    return dict(
        key=key,
        expected=expected,
        previous=files,
        question=qr,
        source=pr,
        read=r,
        writer=w,
        covered=changed(ctx, iq, ip),
    )


def main(plan, first):
    c = cpu()
    begin = perf_counter()
    dest = HERE / "check.json"
    if (
        not __debug__
        or dest.exists()
        or sha(HERE / "protocol.md") != plan
        or sha(BEFORE / "result.json") != PREVIOUS
        or first != FIRST
    ):
        raise ValueError("Need the original plan, programs, example seal and first model")
    code = {f: sha(f) for f in FILES}
    examples = read(BEFORE / "result.json")
    assert examples["fit"] == FIT
    net = Model(layer=Input("trained"))
    ctx = Context.trained(pin=first)
    records = []
    with TemporaryDirectory() as temp:
        for lang, (q, p, a, b) in CASES.items():
            assert p.count(a) == p.count(b) == 1
            swapped = p.replace(a, "\ufffd").replace(b, a).replace("\ufffd", b)
            for style, page, want in [("intact", p, a), ("swapped", swapped, b)]:
                ref = examples["panels"][lang][style]
                assert want == ref["expected"] and sha(
                    BEFORE / (lang + "-" + style) / "bare/answer.html"
                ) == sha(BEFORE / (lang + "-" + style) / "wire/answer.html")
                result = case(Path(temp), lang + "-" + style, want, net, ctx, q, page)
                assert result["writer"]["stop"] == ref["stop"]
                assert result["writer"]["visible"] == ref["count"]
                assert (
                    unpack((BEFORE / (lang + "-" + style) / "bare/answer.html").read_bytes()).fingerprint
                    == ref["fingerprint"]
                )
                records.append(result)
    assert len(records) == 4 and code == {f: sha(f) for f in FILES}
    summary = dict(
        layouts=len(records),
        cli=2 * len(records),
        forms=4 * 2 * len(records),
        sites=sum(len(r["covered"]["positions"]) for r in records),
        invisible=sum(r["covered"]["max_ink_leak"] == 0 for r in records),
        prediction_changes=sum(
            x > 0 for r in records for x in r["covered"]["prediction_minus_erased_l2"]
        ),
        target_changes=sum(x > 0 for r in records for x in r["covered"]["true_minus_erased_l2"]),
        reader_exact=sum(r["read"]["exact"] for r in records),
        writer_exact=sum(r["writer"]["exact"] for r in records),
    )
    cost = receipt(c, begin)
    assert cost["seconds"] < 1800 and cost["swap_bytes"] == 0
    write(
        dest,
        dict(
            plan=plan,
            writer=FIT,
            old=PREVIOUS,
            prediction=first,
            code=code,
            cases=records,
            summary=summary,
            cost=cost,
        ),
    )
    print(sha(dest), summary, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
