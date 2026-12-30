"""Research instrument for tracing a written answer back to ink on either input.

The call accepts only the two input fields. It never receives a reference answer.
All addresses and marks can be checked without loading the networks.
"""

from pathlib import Path
from dataclasses import dataclass
import json
import os

import torch
from safetensors.torch import load
from equisymbol import page_packets as io
from equisymbol import continuing_ink as painter
from equisymbol.story_writer import Desk
from equisymbol.stream_camera import Reader
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon


PROJECT = Path(__file__).resolve().parents[1]
ASSETS = PROJECT / ".local/stream-v1/continuing-ink"
PINS = {
    "study/alphabet.eqg": "b9b6760ba52685e1cdc015ca3d6780405dd0d221f84d4a2038ce9e03acae432a",
    "restart/weights.safetensors": "9f3a008ef1a003cf0e1877492d009129f2157c8b337e9b9ed12f05e60c959ef3",
    "continue/weights.safetensors": "7c8ee153d34bf46652d1d0eb3e3cceedefc2113af639a3f45b569679d6abcd3b",
}
NAMES = ("root", "restart", "continue", "disabled")
ORIGINS = ("drawing", "point", "step")


def checked(name):
    raw = (ASSETS / name).read_bytes()
    if io.digest(raw) != PINS[name]:
        raise ValueError("Different drawing model or alphabet")
    return raw


def exposed(files, key, camera, source, proposed):
    """Keep the photograph and the model's approximation on distinct wires."""
    if len(source) != len(proposed):
        raise ValueError("Reading changed the number of pictures")
    region = camera.region(0, len(source)) if camera is not None else None
    picture = camera.original if region is not None else None
    return {
        "input": io.packet(key, files, source, photo=picture, boxes=region),
        "proposed": io.packet(key + "-proposed", files, proposed),
    }


def address(route, site, n_question, n_page):
    if route == 0 and site == -1:
        return None, None
    if route in (1, 2):
        if 0 <= site < n_question:
            key, position = "question", site
        elif n_question < site <= n_question + n_page:
            key, position = "page", site - n_question - 1
        else:
            raise ValueError("A copy must have a valid source")
        if route == 2 and position == 0:
            raise ValueError("The first site in a field has no predecessor")
        return key, position
    raise ValueError("Invalid writing action")


def answer(files, key, surface, evidence, stop, provenance, **extra):
    raw = visible = None
    if surface is not None:
        if len(surface) != len(evidence) or len(evidence) != len(provenance):
            raise ValueError("Attribution lost a mark")
        raw = io.packet(key + "-evidence", files, evidence)
        visible = io.packet(key, files, surface)
    elif evidence is not None or provenance:
        raise ValueError("A blank reply cannot cite a mark")
    return dict(stop=stop, trace=provenance, proposed=visible, evidence=raw, **extra)


def quote(files, out):
    if out.word is None:
        if out.right - out.left != len(out.visible):
            raise ValueError("Incomplete range")
        path = [
            dict(route="range", field="page", site=i)
            for i in range(out.left, out.right)
        ]
    else:
        path = [dict(route="bank", field=None, site=None) for _ in out.visible.cells]
    return answer(
        files,
        "root",
        out.visible,
        out.source,
        "complete",
        path,
        bank=out.word,
        range_or_bank_probability=float(out.probability),
    )


def written(files, key, result, nq, np):
    trace = []
    n = 0 if result.surface is None else len(result.surface)
    if len(result.trace) != n + 1 or (result.trace[-1][0] == 0) != (
        result.stop == "eos"
    ):
        raise ValueError("Invalid terminal decision")
    for i, (code, route, site, p, part, draw, gate, total) in enumerate(
        result.trace[:n]
    ):
        field, position = address(route, site, nq, np)
        if (i == 0 and route == 2) or (route == 2 and key != "continue"):
            raise ValueError("Invalid movement")
        trace.append(
            dict(
                route=ORIGINS[route],
                field=field,
                site=position,
                code=code,
                probability=p,
                part=part,
                draw=draw,
                rate=gate,
                total=total,
                crossing=i in result.crossings,
            )
        )
    return answer(
        files,
        key,
        result.surface,
        result.evidence,
        result.stop,
        trace,
        terminal=list(result.trace[-1]),
    )


@dataclass
class Trial:
    record: dict
    files: dict

    def save(self, path):
        directory = Path(path)
        directory.mkdir(mode=0o700, parents=True)
        io.material(directory, self.files)
        with (directory / "trace.json").open("x", encoding="utf-8") as fd:
            json.dump(
                self.record,
                fd,
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            fd.write("\n")


class WriterStudy:
    def __init__(self, desk, writers):
        self.desk = desk
        self.writers = writers

    @classmethod
    def load(cls, device="cuda:0"):
        if device.startswith("cuda"):
            torch.cuda.set_per_process_memory_fraction(0.92, torch.device(device))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
        torch.set_float32_matmul_precision("highest")
        camera = Reader.load(device=device, graphs=False)
        alphabet = Carrier.receive(lexicon(), checked("study/alphabet.eqg")).ink
        desk = Desk(camera, alphabet)
        writers = {}
        for arm in ("restart", "continue"):
            model = painter.Writer(len(alphabet) + 1, arm == "continue")
            model.load_state_dict(
                load(checked(arm + "/weights.safetensors")), strict=True
            )
            writers[arm] = model.eval().requires_grad_(False).to(device)
        return cls(desk, writers)

    @torch.inference_mode()
    def ask(self, page, question):
        pk, source = io.value(page, 4096)
        qk, query = io.value(question, 256)
        item = self.desk.read(source, query)
        view = item.observation.observation
        field = view.original
        p = field.stream(0, len(field))
        x = field.stream(0, len(field), proposed=True)
        q = view.question
        y = item.question.source if item.question is not None else q
        files = {}
        docs = dict(
            page=exposed(files, "page", field, p, x),
            question=exposed(files, "question", item.question, y, q),
        )
        if (*y.cells, None, *p.cells) != item.raw:
            raise ArithmeticError("The evidence layer lost alignment")
        outputs = dict(root=quote(files, item.observation.output))
        for key in NAMES[1:]:
            off = key == "disabled"
            model = self.writers["continue" if off else key]
            outputs[key] = written(
                files, key, item.write(model, disable=off), len(q), len(p)
            )
        return Trial(
            dict(
                schema=1,
                inputs=dict(page=pk, question=qk),
                documents=docs,
                answers=outputs,
                assets=PINS,
            ),
            files,
        )


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Compare the four page and story policies on your own page"
    )
    for name, file in (("passage", "page"), ("ask", "read")):
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("--" + name, metavar="TEXT")
        group.add_argument(
            "--" + file,
            metavar="PATH",
            help="A photo, .eqg stream, .txt file or .json array of native vocabulary IDs",
        )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="A new private directory for the proposals, source and proof",
    )
    args = parser.parse_args()
    root = args.out.absolute()
    if root.exists():
        parser.error("Output directory already exists")
    page = io.blob(args.page) if args.page else args.passage
    q = io.blob(args.read) if args.read else args.ask
    io.value(page, 4096)
    io.value(q, 256)
    os.chdir(PROJECT)
    torch.set_num_threads(1)
    response = WriterStudy.load().ask(page, q)
    response.save(root)
    from equisymbol import trace_view

    with (root / "index.html").open("xb") as f:
        f.write(trace_view.build([trace_view.one(response.record, response.files)]))
    print(
        json.dumps(
            {
                k: dict(
                    stop=r["stop"],
                    glyphs=len(r["trace"]),
                    text=(r["proposed"] or {}).get("text"),
                )
                for k, r in response.record["answers"].items()
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
