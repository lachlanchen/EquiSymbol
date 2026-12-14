"""Check a single-page visual QA command, including unseen physical answers."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import subprocess
import sys

import numpy as np
from PIL import Image

from radial import quote_visual_page as interface
from radial.glyph_input import GlyphInput, digest
from radial.stream_edges import Edges, STARTS
from radial.stream_folio import Folio, Glyph
from radial.stream_ink_sheet import unpack
from radial.stream_selection_base import lexicon
from radial.stream_exchange import dumps, loads
from radial.stream_unlabelled_reader import CAMERA
from research import emit_stream_page_quotation as trial, grade_stream_page_quotation as score
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write

REGISTER = "e0a3efddfe4b3d41f24c1b0546c37bed09cddc1aeb4815e2ab1bdf41d557d20b"
HERE = score.ROOT / "interface"
OUT = HERE / "replay.json"
EXAMPLES = Path("evidence/stream-v1/visual-selection/attention/transfer/examples")
HOME = trial.fit.HERE / "interface"
CODE = (
    "radial/quote_visual_page.py",
    "radial/stream_visual_quotation.py",
    "radial/stream_unlabelled_reader.py",
    "radial/stream_edges.py",
    "radial/glyph_input.py",
    "research/replay_stream_quote_interface.py",
)


def prepare(pin):
    if not __debug__ or not pin or sha(score.OUT) != pin or sha(HERE / "protocol.md") != REGISTER:
        raise ValueError("Original trial result required")
    result = read(score.OUT)
    summary, log = trial.validate(result["freeze"])
    previous = list(load_rows(score.LEDGER, result["ledger"]))
    articles = {}
    selected = []
    for index, (row, run) in enumerate(zip(previous, log, strict=True)):
        assert row["index"] == run["index"] == index and row["view"] == run["view"]
        if row["view"] != "mixed":
            continue
        lang = row["lang"]
        seen = articles.setdefault(lang, {})
        doc = index // 6
        if len(seen) < 8 or doc in seen:
            seen.setdefault(doc, []).append(index)
            selected.append((index, lang))
    assert set(articles) == {"en", "zh"} and len(selected) == 32
    for docs in articles.values():
        assert len(docs) == 8 and all(
            len(pair) == 2 and pair[1] == pair[0] + 1 for pair in docs.values()
        )
    return selected, log, summary["bindings"]["fits"]["pages"]


def false(page):
    return Folio(
        tuple(
            replace(
                c,
                text="质",
                suggested="a",
                confidence=1.0,
                line=8,
                method="sidelabel",
                box=(7, 3, 7 + c.width, 3 + c.height),
            )
            for c in page.cells
        )
    )


def draw(index):
    y, x = np.mgrid[:19, :23]
    tile = np.stack(
        [
            (x * 29 + 3 + index) % 256,
            (y * 13 + 241) % 256,
            ((x + y) * 17 + index // 256) % 256,
            ((31 * x + 9 * y) % 256) * (x > 0),
        ],
        axis=-1,
    ).astype(np.uint8)
    return Glyph.from_image(Image.fromarray(tile))


def verify_record(answer, page, layer, joint):
    orig = answer.coordinate
    edge, errors = Edges.receive(orig)
    assert (edge.left, edge.length) == (answer.start, len(answer.pictures)) and not any(errors)
    assert edge.subset(page).strip_labels() == answer.pictures
    broken = bytearray(orig)
    broken[0] ^= 2
    broken[2 * STARTS // 8] ^= 16
    assert Edges.receive(bytes(broken)) == (edge, (1, 1))
    try:
        Edges.receive(bytes(len(orig)))
    except ValueError:
        pass
    else:
        raise AssertionError("A blank coordinate was accepted")
    a = answer.pictures
    files = layer.export(layer.inspect(a))
    assert unpack(files["input.html"]) == a
    assert Folio.join([files[f] for f in sorted(files) if f.endswith(".png")]) == a
    packet = dumps(joint.encode(a))
    assert joint.read(loads(packet, joint)).cells.strip_labels() == a
    return dict(
        begin=answer.start,
        end=answer.stop,
        score=answer.probability,
        second=answer.alternative,
        visual=a.fingerprint,
        coordinate=digest(orig),
        html=digest(files["input.html"]),
        wire=digest(packet),
    )


def choose(reader, q, p):
    t = perf_counter()
    a = reader.select(q, p)
    dt = perf_counter() - t
    assert reader.select(q.strip_labels(), p.strip_labels()) == a
    assert reader.select(false(q), false(p)) == a
    return a, dt


def frames(folder, name, page):
    out = []
    for i, b in enumerate(page.pages(columns=16)):
        path = folder / (name + str(i) + ".png")
        path.write_bytes(b)
        out.extend(["--" + name + "-frame", str(path)])
    return out


def fresh(pin, folder, question, source, expected):
    folder.mkdir()
    output = folder / "answer"
    args = (
        ["--question", question] if isinstance(question, str) else frames(folder, "question", question)
    )
    args += frames(folder, "source", source)
    cmd = [
        "/usr/bin/time",
        "-f",
        "%M",
        "-o",
        str(folder / "memory"),
        sys.executable,
        "-m",
        "radial.quote_visual_page",
        "--release",
        pin,
        "--output",
        str(output),
        "--diagnostic",
        *args,
    ]
    start = perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, timeout=180, check=True)
    duration = perf_counter() - start
    info = read(output / "selection.json")
    files = {p.name: p.read_bytes() for p in output.iterdir() if p.name != "selection.json"}
    assert {p: digest(b) for p, b in files.items()} == info["files"]
    assert info["source"] == source.fingerprint
    assert json.loads(proc.stdout)["visual"] == info["visual"] == expected.pictures.fingerprint
    assert files["answer.edge"] == expected.coordinate
    assert expected.probability == info["probability"] and expected.alternative == info["runner_up"]
    assert unpack(files["answer.html"]) == expected.pictures
    assert Folio.join([files[f] for f in sorted(files) if f.endswith(".png")]) == expected.pictures
    assert source.take(d["position"] for d in info["addresses"]).strip_labels() == expected.pictures
    return dict(
        seconds=duration,
        peak_bytes=1024 * int((folder / "memory").read_text()),
        receipt=sha(output / "selection.json"),
        output=info["visual"],
        pixels=info["files"],
    )


def main(pin):
    cg = cpu()
    active = perf_counter()
    if OUT.exists() or HOME.exists():
        raise FileExistsError("Keep earlier replay")
    chosen, results, fit = prepare(pin)
    inputs = trial.inputs()
    _codec, joint = lexicon()
    layer = GlyphInput()
    begin = perf_counter()
    reader = interface.VisualQuote.load(pin, diagnostic=True)
    load = perf_counter() - begin
    assert reader.fit == fit
    asset = read(score.ROOT / "fit-pages.json")
    costs = dict(camera=CAMERA.stat().st_size, net=Path(asset["file"]).stat().st_size)
    ticks = []
    ledger = []
    groups = {"en": Counter(), "zh": Counter()}
    executed = {}
    first = set()
    with TemporaryDirectory(dir=HOME.parent) as tmp:
        folder = Path(tmp) / "tests"
        folder.mkdir()
        for i, lang in chosen:
            q, p = trial.earlier.cases.case(joint, inputs[i])
            orig = results[i]
            assert orig["q_pixels"] == q.fingerprint and orig["p_pixels"] == p.fingerprint
            gpu = orig["arms"]["pages"]
            a, dt = choose(reader, q, p)
            ref = verify_record(a, p, layer, joint)
            r = a.start
            new = draw(i)
            assert new not in p.strip_labels().cells and new not in q.strip_labels().cells
            edit = Folio((*p.cells[:r], new, *p.cells[r + 1 :]))
            b, td = choose(reader, q, edit)
            ticks.extend((dt, td))
            answer = verify_record(b, edit, layer, joint)
            same = (a.start, a.stop) == (gpu["left"], gpu["right"])
            if same:
                assert gpu["sha256"] == ref["visual"]
            selected = b.start <= r < b.stop
            assert selected == (new in b.pictures.cells)
            if selected:
                assert b.pictures.cells[r - b.start] == new
            changes = dict(
                checked=1,
                matched=same,
                selected=selected,
                left_changed=a.start != b.start,
                right_changed=a.stop != b.stop,
                unchanged=a.coordinate == b.coordinate,
            )
            groups[lang].update(changes)
            ledger.append(
                dict(
                    index=i,
                    lang=lang,
                    q=q.fingerprint,
                    p=p.fingerprint,
                    gpu=dict(
                        left=gpu["left"],
                        right=gpu["right"],
                        visual=gpu["sha256"],
                        probability=gpu["probability"],
                    ),
                    raw=ref,
                    drawing=new.digest,
                    edited=answer,
                    checks=changes,
                    seconds=[dt, td],
                )
            )
            is_first = lang not in first
            if is_first:
                executed[lang] = fresh(pin, folder / lang, q, p, a)
                executed[lang + "-insert"] = fresh(pin, folder / (lang + "-insert"), q, edit, b)
                first.add(lang)
            if selected and lang + "-hit" not in first:
                first.add(lang + "-hit")
                if not is_first:
                    executed[lang + "-hit"] = fresh(pin, folder / (lang + "-hit"), q, edit, b)
                # The packet, not its decoded words, must contain the unusual drawing.
                packet = dumps(joint.encode(b.pictures))
                test = joint.read(loads(packet, joint)).cells.strip_labels()
                assert test.cells[r - b.start].rgba == new.rgba
        demo = {}
        for name, q in (
            ("river", "长江流入哪里？"),
            ("solar", "What passes between Earth and the Sun?"),
        ):
            path = EXAMPLES / (name + "-source-000.png")
            p = Folio.read(path.read_bytes())
            a, dt = choose(reader, layer(q), p)
            called = fresh(pin, folder / name, q, p, a)
            demo[name] = dict(
                source=sha(path), command=called, seconds=dt, result=verify_record(a, p, layer, joint)
            )
        agree = all(v["matched"] == v["checked"] == 16 for v in groups.values())
        inserted = all(v["selected"] >= 1 for v in groups.values())
        assert sha(score.OUT) == pin
        cost = receipt(cg, active)
        assert cost["peak_bytes"] < 4 * 2**30 and cost["seconds"] < 2400 and cost["swap_bytes"] == 0
        folder.rename(HOME)
    decision = dict(
        matches=agree, travel=inserted, qualified=reader.usage == "numerical" and agree and inserted
    )
    write(
        OUT,
        dict(
            protocol=REGISTER,
            source=pin,
            bindings={p: sha(p) for p in CODE},
            weights=asset["weights"],
            sizes=costs,
            fit=fit,
            load=load,
            groups=groups,
            records=ledger,
            fresh=executed,
            examples=demo,
            seconds=median(ticks),
            decision=decision,
            cost=cost,
        ),
    )
    print("ok", sha(OUT), groups, decision, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
