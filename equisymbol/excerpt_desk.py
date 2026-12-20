"""Ask for original historical drawings and the type beside them on a photographed page."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
import json
import os

import torch
from radial.stream_folio import Folio, png
from radial.ilm.tokens import lexicon
from . import paired_excerpts as core
from .visual_dialogue import exchange
from .visible_reply import Carrier
from . import visual_workspace as wire

UI = Path(__file__).with_name("excerpt_ui")
E = core.E


def load(pin, experimental):
    card = json.loads(core.checked(E / "result.json", pin))
    state = json.loads(core.checked(E / "freeze.json", card["freeze"]))
    output = json.loads(core.checked(E / "output.json", state["output"]))
    if state["fit"] != output["weights"] or card["accepted"] != all(
        card["gates"].values()
    ):
        raise ValueError("Inconsistent qualification records")
    if not card["accepted"] and not experimental:
        raise ValueError(
            "These weights are experimental. For inspection, specify --experimental."
        )
    return core.Reader.load(state["fit"]), dict(
        release=pin,
        result=card["accepted"],
        weights=state["fit"],
        camera=output["bindings"]["equisymbol/scan_alphabet.py"],
        parameters=output["parameters"],
        classes=len(output["labels"]) - 1,
    )


@torch.inference_mode()
def answer(reader, about, scan, value):
    t = perf_counter()
    page = reader.open(scan)
    opening = perf_counter()
    question, plan, reply = page.ask(value)
    finish = perf_counter()
    items = page.leaf.items
    camera = page.leaf.evidence()
    for row in camera["items"]:
        row.pop("reading")
    assets = {
        "page.png": png(page.leaf.plane),
        "question.png": exchange.preview(question),
        "question.eqg": Carrier.make(lexicon(), question).payload,
    }
    rendered = []
    if reply.packet is not None:
        assets["answer.eqg"] = reply.packet.payload
        assets["answer.png"] = exchange.preview(reply.packet.ink)
        for j, part in enumerate(reply.runs):
            p = part["start"]
            n = part["cells"]
            cells = Folio(reply.packet.ink.cells[p : p + n])
            item = items[part["address"]]
            source = item.original if part["kind"] == "drawing" else item.strip
            f = f"runs/{j+1}"
            raw = png(source.original())
            assets[f + ".png"] = (
                exchange.preview(cells) if part["kind"] == "type" else raw
            )
            assets[f + ".eqg"] = Carrier.make(lexicon(), cells).payload
            if part["kind"] == "type":
                assets[f + "-source.png"] = raw
            rendered.append(
                dict(
                    **part,
                    box=source.box,
                    file=f + ".png",
                    glyphs=f + ".eqg",
                    original=f + "-source.png"
                    if part["kind"] == "type"
                    else f + ".png",
                )
            )
    info = dict(
        reader=about,
        source=core.sha256(scan).hexdigest(),
        camera=camera,
        question=question.fingerprint,
        plan=plan.record(),
        response=reply.record(),
        pieces=rendered,
        seconds=dict(open=opening - t, question=finish - opening, end=finish - t),
        files={k: core.sha256(data).hexdigest() for k, data in assets.items()},
    )
    return info, assets


class Excerpts:
    def __init__(self, reader, about, other=None):
        self.reader = reader
        self.about = about
        self.other = other

    def submit(self, request):
        if not isinstance(request, dict) or request.get("op") != "excerpt":
            if self.other is not None:
                return self.other.submit(request)
            raise ValueError("Expected a page and a question")
        if set(request) != {"op", "source", "question"}:
            raise ValueError("Supply only the page and its question")
        src = wire.photograph(request["source"], 32_000_000)
        part = request["question"]
        if isinstance(part, dict) and len(part) == 1:
            if "eqg" in part:
                q = Carrier.receive(lexicon(), wire.received(part["eqg"]))
            elif (
                "text" in part
                and isinstance(part["text"], str)
                and 1 <= len(part["text"]) <= 256
            ):
                q = part["text"]
            elif "tokens" in part:
                q = exchange.pieces(part["tokens"])
            elif "image" in part:
                q = wire.photograph(part["image"], 4_000_000)
            else:
                raise ValueError("Check the question input")
        else:
            raise ValueError("Supply one question")
        data, assets = answer(self.reader, self.about, src, q)
        return dict(record=data, files={k: wire.encoded(v) for k, v in assets.items()})


def mount(server, example=None):
    for url, file, mime in (
        ("/excerpts", "index.html", "text/html"),
        ("/excerpts.js", "desk.js", "text/javascript"),
        ("/excerpts.css", "desk.css", "text/css"),
    ):
        body = (UI / file).read_bytes()
        if url == "/excerpts":
            if "/see" in server.files:
                body = body.replace(b'href="/see" hidden', b'href="/see"')
            if example is not None:
                body = body.replace(b'id="example" hidden', b'id="example"')
        server.files[url] = (body, mime + "; charset=utf-8")
    if example is not None:
        raw = wire.photograph(wire.encoded(example), 32_000_000)
        server.files["/leaf.png"] = (
            raw if raw.startswith(b"\x89PNG\r\n\x1a\n") else png(core.ink.photo(raw)),
            "image/png",
        )
    if "/see" in server.files:
        old, mime = server.files["/see"]
        server.files["/see"] = (
            old.replace(
                b"<nav>",
                '<nav><a href="/excerpts" data-t="Illustrations|字形图">Illustrations</a>'.encode(),
                1,
            ),
            mime,
        )
    return server


@contextmanager
def serve(reader, about, port=0, example=None):
    from .lightbox import Local

    with Local(Excerpts(reader, about), port) as server:
        server.files.clear()
        mount(server, example)
        server.files["/"] = server.files["/excerpts"]
        yield server


def main(argv=None):
    import cv2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True)
    parser.add_argument("--experimental", action="store_true")
    modes = parser.add_subparsers(dest="op", required=True)
    ask = modes.add_parser("answer")
    ask.add_argument("page")
    group = ask.add_mutually_exclusive_group(required=True)
    for key in ("question", "image", "tokens", "glyphs"):
        group.add_argument("--" + key)
    ask.add_argument("--out", type=Path, required=True)
    studio = modes.add_parser("serve")
    studio.add_argument("--port", type=int, default=0)
    studio.add_argument(
        "--example",
        type=Path,
        help="One operator-selected local scan to show in this browser",
    )
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    reader, about = load(args.result, args.experimental)
    if args.op == "serve":
        example = exchange.raw(args.example, 24 << 20) if args.example else None
        with serve(reader, about, args.port, example) as srv:
            print(srv.url + "/excerpts", flush=True)
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
        return
    key = next(
        k
        for k in ("question", "image", "tokens", "glyphs")
        if getattr(args, k) is not None
    )
    q = exchange.read("text" if key == "question" else key, getattr(args, key))
    rec, assets = answer(reader, about, exchange.raw(args.page, 24 << 20), q)
    exchange.save(args.out, rec, assets)
    print(rec["response"]["status"], args.out / "reply.json")


if __name__ == "__main__":
    main()
