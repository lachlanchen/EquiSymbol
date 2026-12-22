"""Exercise the installed module in a clean directory with no scoring keys."""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import sys
import json
from time import perf_counter

import cv2
import torch
from equisymbol import read_visually as app
from equisymbol.visual_dialogue import reading, ink, exchange
from radial.stream_folio import Folio, Glyph
from radial.ilm.tokens import vocabulary

PLAIN = "How many minutes are in two hours?"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def issue(output, key, call):
    dest = output / key
    t = clock()
    response = call()
    elapsed = clock() - t
    info = response.save(dest)
    meta = dest / "reply.json"
    data = json.loads(meta.read_bytes())
    assert set(info["files"]) == set(data["files"])
    for k, v in data["files"].items():
        assert digest(dest / k) == v
    ink_out = reading.opaque((dest / "answer.eqg").read_bytes())
    if data.get("task") == "selection":
        assert ink_out == response.answer.glyphs
        assert (
            reading.opaque((dest / "command.eqg").read_bytes())
            == response.result.command.glyphs
        )
    else:
        assert ink_out == response.answer.displayed.ink
        assert (
            reading.opaque((dest / "decisions.eqg").read_bytes()) == response.answer.raw
        )
        assert (dest / "answer.png").read_bytes() == exchange.preview(ink_out)
    serial_s = clock() - t - elapsed
    print("issued", key, round(elapsed, 3), round(serial_s, 3), flush=True)
    return dict(
        path=key,
        manifest=digest(meta),
        answer=data["files"]["answer.eqg"],
        seconds=elapsed,
        save_check_s=serial_s,
    )


def forms(model, out, asks, pages):
    first = out / "01" / "first"
    question = asks[0]["question"]
    sheet = pages[asks[0]["source"]]
    qstream = first / "question" / "glyphs.eqg"
    ids = dict(vocabulary="native", ids=vocabulary().encode(question))
    native = out / "native.json"
    native.write_text(json.dumps(ids))
    calls = {}
    for tag, option, value, page in [
        ("tokens", "--tokens", native, None),
        ("glyphs", "--glyphs", qstream, None),
        ("picture", "--image", first / "request.png", None),
        ("placed", "--text", question, first / "page"),
    ]:
        q = app.file_input(option, str(value))
        src = sheet if page is None else app.file_input("--page", str(page))
        calls[tag] = issue(
            out, "checks/" + tag, lambda x=q, y=src: model.short(x, page=y)
        )
    raw = reading.opaque((first / "answer.eqg").read_bytes())
    if len(raw):
        calls["again"] = issue(
            out, "checks/again", lambda: model.short("What word is shown?", page=raw)
        )
    return calls


def run(root, stage, model):
    rows = json.loads((root / "requests.json").read_bytes())
    out = root / "output"
    out.mkdir()
    ordinary = {}

    def plain(spec):
        ordinary[spec] = issue(
            out, spec, lambda: model.ask(PLAIN, sight=True, limit=64)
        )

    plain("before")
    pages = {}
    timings = {}
    for item in rows:
        key = item["source"]
        if key in pages:
            continue
        orig = (root / (key + ".png")).read_bytes()
        t = clock()
        page = model.page(orig)
        dt = clock() - t
        assert page.page is not None
        assert ink.visual_hash(page.picture()) == ink.visual_hash(ink.photo(orig))
        pages[key] = page
        timings[key] = dict(
            seconds=dt, words=len(page.glyphs), pixels=ink.visual_hash(page.picture())
        )
    assert len(pages) == 4 and len(rows) == 16
    log = {}
    for q in rows:
        tag = "%02d" % q["id"]
        qtext = q["question"]
        src = pages[q["source"]]
        other = pages[q["donor"]]
        log[tag] = {}
        for mode in (
            ("first", "detail", "different") if stage == "fixed" else ("adaptive",)
        ):
            paper = other if mode == "different" else src
            view = "first" if mode == "different" else mode
            log[tag][mode] = issue(
                out,
                tag + "/" + mode,
                lambda text=qtext, p=paper, v=view: model.short(text, page=p, view=v),
            )
    if stage == "fixed":
        checks = forms(model, out, rows, pages)
        snapshot = root / "free.json"
        snapshot.write_text(
            json.dumps(
                [log, checks], ensure_ascii=False, sort_keys=True, allow_nan=False
            )
        )
        stamp = digest(snapshot)
        print("Free writing sealed", stamp, flush=True)
        options = json.loads((root / "options.json").read_bytes())
        for q in rows:
            tag = "%02d" % q["id"]
            labels = options[tag]
            for mode in ("printed", "conventional", "crossed"):
                log[tag][mode] = issue(
                    out,
                    tag + "/" + mode,
                    lambda item=q, v=mode, menu=labels: model.select(
                        item["question"],
                        page=pages[item["source"]],
                        options=menu,
                        method=v,
                    ),
                )
        picture = pages[rows[0]["source"]].picture().crop((322, 61, 380, 82))
        mark = Folio((Glyph.from_image(picture),)).strip_labels()
        anonymous = "Which drawing is a sample of the blue line?"
        if reading.take(mark).spelling() is not None:
            raise ValueError("Expected a tile outside the alphabet")
        choices = ["cos", "log", mark, "tan"]
        checks["anonymous"] = issue(
            out,
            "checks/anonymous",
            lambda: model.select(
                anonymous, page=pages[rows[0]["source"]], options=choices
            ),
        )
        assert reading.folder(out / "checks/anonymous/option-2").glyphs == mark
    else:
        checks = {}
        stamp = None
    plain("after")
    return dict(
        pages=timings, issued=log, plain=ordinary, checks=checks, free_seal=stamp
    )


def main(directory, stage, pin):
    root = Path(directory)
    assert not list(Path("evidence").rglob("targets.json"))
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    t = perf_counter()
    with app.opened(policy_sha256=pin if pin != "-" else None) as model:
        start = clock()
        if stage == "browser":
            from navigate import visit

            result = visit(root, model)
        elif stage in ("fixed", "adaptive"):
            result = run(root, stage, model)
        else:
            raise ValueError(stage)
        assert not any(
            d.in_use for d in model._desk.photo.panel.deltas.values() if d is not None
        )
        end = clock()
        result.update(
            restore_s=start - t,
            installed_s=end - start,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            about=model.about,
        )
    (root / "run.json").write_text(
        json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
