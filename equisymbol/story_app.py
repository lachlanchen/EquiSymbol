"""An optional short English answer with independent, addressable source ink."""

from pathlib import Path
from dataclasses import dataclass
from threading import RLock
import json
import os

import torch
from safetensors.torch import load
from radial.ilm.tokens import lexicon, partner_bytes
from . import answer_trace as traces, first_mark as law, strip_author
from . import page_packets as io
from .story_writer import Desk
from .stream_camera import Reader as Camera
from .visible_reply import Carrier

ROOT = Path(__file__).resolve().parents[1]
UPDATE = ROOT / ".local/stream-v1/first-mark/fit/deltas.safetensors"
WEIGHT = "5810a897c60bc458e400d0d02e3fd661fb1b7a31dc3cc90803abf61796b1e270"
QUALIFICATION = "7a53f0d51dd248a6a00deae5485f7d3cacb2577f63ffc582e2eed05e7c136c97"
INPUTS = {"story": 4096, "question": 256}


def selection():
    """Read the fixed mode, never choose on the current request."""
    raw = (ROOT / "evidence/stream-v1/first-mark/check.json").read_bytes()
    if io.digest(raw) != QUALIFICATION:
        raise ValueError("Unknown story comparison")
    check = json.loads(raw)
    mode = check["decision"]["application"]
    if not check["verified"] or mode not in ("adapted", "mixed"):
        raise ValueError("No story writer qualified")
    return mode


def ledger(book, result):
    """Index strips by visible marks. Leave the terminal action out of the picture."""
    rebuilt = strip_author.finish(book, result.trace)
    if (rebuilt.surface, rebuilt.stop) != (result.surface, result.stop):
        raise ValueError("The displayed marks differ from the writer's decisions")
    index = []
    start = 0
    for j, (choice, base, visual, mixed, missing) in enumerate(result.trace):
        terminal = j == len(result.trace) - 1
        stop = start if terminal else start + len(book.actions[choice])
        index.append(
            dict(
                start=start,
                end=stop,
                action=choice,
                terminal=terminal,
                language_ln=base,
                guided_ln=visual,
                mixture_ln=mixed,
                released=missing,
            )
        )
        start = stop
    return index


@dataclass
class Response:
    record: dict
    files: dict

    def summary(self):
        r = self.record["answer"]
        return dict(
            mode=self.record["mode"],
            unknown=self.record["unknown"],
            stop=r["stop"],
            marks=(r["proposed"] or {}).get("marks", 0),
            text=(r["proposed"] or {}).get("text"),
        )

    def save(self, directory):
        from .story_card import render

        directory = Path(directory)
        html = render(self)
        directory.mkdir(mode=0o700, parents=True)
        io.material(directory, self.files)
        with (directory / "index.html").open("xb") as f:
            f.write(html)
        with (directory / "trace.json").open("x", encoding="utf-8") as f:
            json.dump(
                self.record,
                f,
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            f.write("\n")


class Story:
    """Only one autoregressive session can attach the language updates at once."""

    def __init__(self, desk, author, meta, mode):
        self.lock = RLock()
        self.desk = desk
        self.author = author
        self.meta = meta
        self.mode = mode

    @classmethod
    def load(cls):
        mode = selection()
        device = "cuda:0"
        torch.cuda.set_per_process_memory_fraction(0.92, torch.device(device))
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        camera = Camera.load(device=device, graphs=False)
        alphabet = Carrier.receive(lexicon(), traces.checked("study/alphabet.eqg"))
        book = law.Strips(alphabet, partner_bytes())
        desk = Desk(camera, alphabet.ink)
        writer = traces.painter.Writer(book.size, True)
        writer.load_state_dict(
            load(traces.checked("continue/weights.safetensors")), strict=True
        )
        writer = writer.eval().requires_grad_(False).to(device)
        trunk, delta, meta = strip_author.language(device)
        strip_author.restore(delta, UPDATE, WEIGHT)
        author = strip_author.Author(book, trunk, delta, writer)
        return cls(
            desk,
            author,
            dict(
                check=QUALIFICATION,
                model=meta,
                adaptation=WEIGHT,
                alphabet=traces.PINS["study/alphabet.eqg"],
                writer=traces.PINS["continue/weights.safetensors"],
                actions=book.digest,
            ),
            mode,
        )

    @torch.inference_mode()
    def ask(self, page, question, *, compare=False):
        pk, source = io.value(page, INPUTS["story"])
        qk, query = io.value(question, INPUTS["question"])
        with self.lock:
            item = self.desk.read(source, query)
            book = self.author.book
            prompt, unknown = book.project(item, lexicon())
            out = self.author.answer([prompt], [item], self.mode)[0]
            control = item.write(self.author.writer) if compare else None

        field = item.observation.observation.original
        n = len(field)
        p = field.stream(0, n)
        x = field.stream(0, n, proposed=True)
        q = item.observation.observation.question
        y = item.question.source if item.question is not None else q
        if (*y.cells, None, *p.cells) != item.raw:
            raise ArithmeticError("Input marks are out of order")
        files = {}
        documents = dict(
            page=traces.exposed(files, "page", field, p, x),
            question=traces.exposed(files, "question", item.question, y, q),
        )
        strips = ledger(book, out)
        # No original mark is claimed for a generated phrase.
        visible = io.packet("answer", files, out.surface) if out.surface else None
        if visible and (
            visible["unidentified"] or visible["marks"] != strips[-1]["end"]
        ):
            raise ValueError("The output proof is incomplete")
        answer = dict(stop=out.stop, proposed=visible, strips=strips)
        controls = {"root": traces.quote(files, item.observation.output)}
        if compare:
            controls["continue"] = traces.written(files, "continue", control, len(q), n)
        return Response(
            dict(
                schema=1,
                inputs=dict(page=pk, question=qk),
                documents=documents,
                unknown=unknown,
                assets=self.meta,
                mode=self.mode,
                answer=answer,
                controls=controls,
            ),
            files,
        )


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Read a short English story locally and inspect the written answer",
        allow_abbrev=False,
    )
    for name, file in (("passage", "page"), ("ask", "read")):
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("--" + name, metavar="TEXT")
        group.add_argument(
            "--" + file,
            metavar="PATH",
            help="Screen image, .eqg, .txt or a JSON array of native vocabulary addresses",
        )
    parser.add_argument("--out", required=True, type=Path, help="New private directory")
    parser.add_argument(
        "--compare", action="store_true", help="Also run the compact character writer"
    )
    args = parser.parse_args()
    dest = args.out.absolute()
    if dest.exists():
        parser.error("The output directory must be new")
    page = io.blob(args.page) if args.page else args.passage
    q = io.blob(args.read) if args.read else args.ask
    io.value(page, 4096)
    io.value(q, 256)
    os.chdir(ROOT)
    torch.set_num_threads(1)
    from radial.vision_device import idle_gpu

    index = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    if not index or "," in index:
        parser.error("Select one GPU in CUDA_VISIBLE_DEVICES")
    with idle_gpu(index) as board:
        if board is None:
            parser.error("The selected GPU is in use or unavailable")
        result = Story.load().ask(page, q, compare=args.compare)
        result.save(dest)
    print(json.dumps(result.summary(), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
