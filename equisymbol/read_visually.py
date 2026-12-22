"""Read typed or visible questions with one model. Save the actual glyph answer.

Use a new output directory. Ordinary questions need no page. A short reading
prints the question, and a choice returns one original option by address.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import json
import torch

from . import visual_desk
from .reading import Segment, file_input
from .visual_dialogue import survey, learned_return
from .visual_dialogue.shared_reader import MEASUREMENTS


class Reader(visual_desk.Reader):
    """One backing model. Every independent request acquires the same lock."""

    def __init__(self, base, device, *, policy_sha256=None):
        super().__init__(base, device)
        self.eye = survey.Eye(self._ink, self._word, self.finder)
        self.policy = None
        if policy_sha256 is not None:
            self.policy = learned_return.Policy.load("full", policy_sha256)
        self.pin = policy_sha256

    @property
    def about(self):
        return dict(super().about, decision_sha256=self.pin)

    def page(self, value):
        """Read the glyphs and their placement once. Keep the full source geometry."""
        with self._gate.turn():
            return self._ink.inspect(value)

    def short(self, *parts, page, view="first"):
        with self._gate.turn(ink=True):
            q = self._ink.compose(*parts)
            material = self._ink.inspect(page)
            return self.eye.question(
                q, material, view, policy=self.policy, pin=self.pin
            )

    def select(self, *parts, page, options, method="printed"):
        with self._gate.turn(ink=True):
            return self._ink.choose(*parts, page=page, options=options, method=method)


@contextmanager
def opened(device="0", folder=None, *, policy_sha256=None):
    with visual_desk.desk.opened(device, folder) as engine:
        yield Reader(
            engine,
            "cpu" if device == "cpu" else "cuda:" + device,
            policy_sha256=policy_sha256,
        )


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    p.add_argument("--folder", type=Path)
    p.add_argument(
        "--policy-sha256", help="Published digest for the optional experimental policy"
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--serve", action="store_true")
    p.add_argument("--port", type=int)
    for key in ("text", "image", "tokens", "glyphs"):
        p.add_argument("--" + key, dest="parts", action=Segment)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--page", help="Image, EQG, or exported page folder")
    source.add_argument("--page-text")
    task = p.add_mutually_exclusive_group()
    task.add_argument("--short", choices=survey.VIEWS)
    task.add_argument("--choose", choices=MEASUREMENTS)
    task.add_argument(
        "--spell", action="store_true", help="Allow exact spelling in ordinary dialogue"
    )
    p.add_argument("--option", dest="items", action=Segment)
    p.add_argument("--option-file", dest="items", action=Segment)
    p.add_argument("--limit", type=int)
    a = p.parse_args(argv)
    if a.policy_sha256 and (
        len(a.policy_sha256) != 64
        or any(c not in "0123456789abcdef" for c in a.policy_sha256)
    ):
        p.error("Expected a full lowercase SHA-256")
    if a.serve:
        if any(
            [
                a.parts,
                a.items,
                a.page,
                a.page_text,
                a.out,
                a.short,
                a.choose,
                a.spell,
                a.limit is not None,
            ]
        ):
            p.error("Use the browser to enter questions with --serve")
        if a.port is not None and not 0 <= a.port <= 65535:
            p.error("Choose a loopback port")
        return a
    if a.port is not None or not a.parts or not a.out or a.out.exists():
        p.error("Supply a question and a fresh output directory, or choose --serve")
    if a.short or a.choose:
        if not (a.page or a.page_text) or a.limit is not None:
            p.error("Supply a page and omit the ordinary answer limit")
    if a.short == "adaptive" and not a.policy_sha256:
        p.error("Use --policy-sha256 with a published release")
    if a.limit is not None and not 1 <= a.limit <= 512:
        p.error("Choose a limit from 1 to 512")
    if a.choose:
        if len(a.items or ()) != 4:
            p.error("Supply four options in order")
    elif a.items:
        p.error("Choose a method with --choose")
    return a


def invoke(reader, args):
    parts = [file_input(k, v) for k, v in args.parts]
    page = file_input("--page", args.page) if args.page else args.page_text
    if args.short:
        return reader.short(*parts, page=page, view=args.short)
    if args.choose:
        options = [
            v if k == "--option" else file_input("--page", v) for k, v in args.items
        ]
        return reader.select(*parts, page=page, method=args.choose, options=options)
    return reader.ask(*parts, page=page, sight=not args.spell, limit=args.limit)


def main(argv=None):
    a = arguments(argv)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    with opened(a.device, a.folder, policy_sha256=a.policy_sha256) as reader:
        if a.serve:
            from .survey_room import Room

            with Room(reader, a.port if a.port is not None else 8198) as room:
                print(f"http://127.0.0.1:{room.server_port}/", flush=True)
                try:
                    room.serve_forever()
                except KeyboardInterrupt:
                    pass
            return
        result = invoke(reader, a)
        info = result.save(a.out)
        print(
            json.dumps(
                dict(
                    glyphs=str(a.out / "answer.eqg"),
                    image=str(a.out / "answer.png"),
                    text=info.get("option_text", info.get("text")),
                    index=info.get("index"),
                    stop=info.get("stop"),
                    view=info.get("final", info.get("method", info.get("mode"))),
                ),
                ensure_ascii=False,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
