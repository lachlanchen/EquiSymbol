"""Read a question and return the answer and its source ink using one local model."""

from __future__ import annotations
from contextlib import contextmanager
import json
import sys
import cv2
import torch

from . import read_visually as desk, read_conditional_ink as camera
from .visual_dialogue import answer_scene


class Reader(desk.Reader):
    """Use one shared network for conversation, questions, and pictured evidence."""

    def __init__(self, base, device, *, policy_sha256=None):
        super().__init__(base, device, policy_sha256=policy_sha256)
        self.locator = camera.Reader.load(device)
        self.eye_parameters = sum(p.numel() for p in self.locator.net.parameters())

    @property
    def about(self):
        base = super().about
        components = dict(base["components"], bilingual_eye=self.eye_parameters)
        return dict(
            base,
            components=components,
            parameters=sum(components.values()),
            bilingual_sha256=self.locator.pin,
        )

    def evidence(self, *parts, page):
        """Give the written answer and an original crop. No hints or supplied answers."""
        with self._gate.turn(ink=True):
            return answer_scene.read(
                self._ink,
                self._word,
                self.locator,
                self._ink.compose(*parts),
                page,
                self.about,
            )


@contextmanager
def opened(device="0", folder=None, *, policy_sha256=None):
    with desk.visual_desk.desk.opened(device, folder) as engine:
        yield Reader(
            engine,
            "cpu" if device == "cpu" else "cuda:" + device,
            policy_sha256=policy_sha256,
        )


def arguments(argv):
    args = list(argv)
    if "--help" in args or "-h" in args:
        print(
            __doc__
            + "\n\n  --evidence     Use a pictured question and write a short answer with original evidence.\n"
            "                 Supply --page or --page-text. Without this flag all ordinary modes remain available.\n"
        )
    paired = "--evidence" in args
    if paired:
        if any(
            k in args for k in ("--short", "--choose", "--serve", "--spell", "--limit")
        ):
            raise SystemExit("Use a page and a question alone with --evidence")
        i = args.index("--evidence")
        args[i : i + 1] = ["--short", "first"]
    parsed = desk.arguments(args)
    parsed.evidence = paired
    return parsed


def invoke(reader, options):
    if not options.evidence:
        return desk.invoke(reader, options)
    parts = [desk.file_input(k, v) for k, v in options.parts]
    page = (
        desk.file_input("--page", options.page) if options.page else options.page_text
    )
    return reader.evidence(*parts, page=page)


def main(argv=None):
    a = arguments(sys.argv[1:] if argv is None else argv)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    with opened(a.device, a.folder, policy_sha256=a.policy_sha256) as model:
        if a.serve:
            from .evidence_room import Room

            with Room(model, a.port if a.port is not None else 8198) as room:
                print(f"http://127.0.0.1:{room.server_port}/", flush=True)
                try:
                    room.serve_forever()
                except KeyboardInterrupt:
                    pass
            return
        result = invoke(model, a)
        info = result.save(a.out)
        summary = dict(
            glyphs=str(a.out / "answer.eqg"),
            image=str(a.out / "answer.png"),
            text=info.get("option_text", info.get("text")),
            stop=info.get("stop"),
        )
        if a.evidence:
            summary.update(
                evidence=str(a.out / "evidence.eqg"),
                crop=str(a.out / "evidence.png"),
                marked=str(a.out / "marked.png"),
                box=info["trace"]["box"],
                notice=info["notice"],
            )
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
