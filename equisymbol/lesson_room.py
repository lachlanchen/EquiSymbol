"""Read with a completed local course in the same browser as the reference model.

Run python -m equisymbol.lesson_room CHECKPOINT. Only an operator starting the
process can name the checkpoint. The browser sees its digest and update count.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from . import glyph_table, language, learn_pages as lessons, reading_recipes
from .visual_dialogue import reading_notebook

NAME = "local"


@dataclass(frozen=True, slots=True)
class Edition:
    folder: Path
    receipt: str
    weights: str
    steps: int

    @classmethod
    def open(cls, folder, pin=None):
        path = Path(folder).resolve(strict=True)
        recorded = lessons.digest((path / "fit.json").read_bytes())
        if pin is not None and pin != recorded:
            raise ValueError("Wrong checkpoint receipt")
        _, meta = lessons.restore(path, recorded, training=False)
        if (
            not lessons.integer(meta.get("step"))
            or meta["step"] <= 0
            or meta.get("progress", {}).get("completed") is not True
        ):
            raise ValueError("Finish the local course first")
        return cls(path, recorded, meta["files"]["weights.safetensors"], meta["step"])

    def public(self):
        return dict(receipt=self.receipt, weights=self.weights, steps=self.steps)


class Writers:
    # Route the extra writer through the existing shared-backbone notebook.
    # In particular there is no second model or persistent adapter hook.
    compiled_arms = (NAME,)

    def __init__(self, model, edition):
        self.core = model
        self.base = model._writers
        self.app = self.base.app
        self.edition = edition
        self.pins = dict(self.base.pins, local=edition.weights)

    @property
    def about(self):
        base = self.base.about
        parts = dict(base["components"], local_rotation=lessons.rotate.COUNT)
        return dict(
            base,
            components=parts,
            parameters=sum(parts.values()),
            local=self.edition.public(),
        )

    def key(self):
        return (
            NAME,
            self.edition.receipt,
            reading_recipes.identity(self.app, "original"),
        )

    def ask(
        self,
        arm,
        question,
        *,
        history=None,
        follow=False,
        page=None,
        sight=True,
        **options,
    ):
        if arm != NAME:
            return self.base.ask(
                arm,
                question,
                history=history,
                follow=follow,
                page=page,
                sight=sight,
                **options,
            )
        if sight is not True:
            raise ValueError("Local lessons require a pictured question")
        with self.core._lock:
            stamp = self.key()
            if follow and (
                not isinstance(history, reading_recipes.History)
                or history.key != stamp
                or page is not None
            ):
                raise ValueError("Continue with the same local reader, or start again")
            with lessons.personal(
                self.core, self.edition.folder, pin=self.edition.receipt
            ) as agent:
                note = reading_notebook.Notebook(agent.reader)
                if follow:
                    note._state = history.state
                turn = note.ask(
                    question,
                    page=page,
                    mode="whole",
                    follow=follow,
                    sight=True,
                    **options,
                )
                state = (
                    reading_recipes.History(stamp, note._state)
                    if note.history is not None
                    else None
                )
            if self.key() != stamp:
                raise RuntimeError("Reader changed during the question")
            return turn, state


def interface(script):
    """Install the option after constructing the reading table and before hello."""
    text = script.decode("utf8")
    insertion = """const lesson = document.createElement("option");
lesson.value = "local";
lesson.dataset.zh = "本地课程";
lesson.textContent = "Local lessons";
$("arm").prepend(lesson);
"""
    controls = """  if (ui.arm === "local" && ask) {
    $("sight").checked = true;
    $("sight").disabled = true;
  }
  if (ui.ready) {
    const title = ui.arm === "local" && ask
      ? lang("Local", "本地") + " · " + ui.model.local.weights.slice(0, 8)
      : "Qwen3-VL · 8B";
    $("device").textContent = title;
    $("device").title = ui.model.local.weights;
  }
"""
    for old, new in [
        ("const lang = (en, zh)", insertion + "const lang = (en, zh)"),
        (
            '  ui.question = null;\n  ui.arm = "original";',
            '  ui.question = null;\n  ui.arm = "local";',
        ),
        (
            '  $("limit").disabled = busy || !exists || locate;',
            '  $("limit").disabled = busy || !exists || locate;\n' + controls,
        ),
    ]:
        if text.count(old) != 1:
            raise ValueError("Incompatible browser files")
        text = text.replace(old, new)
    return text.encode("utf8")


class Room(glyph_table.Room):
    def dispatch(self, key, msg, send):
        reply = super().dispatch(key, msg, send)
        if reply.get("answer", {}).get("arm") == NAME:
            reply["answer"]["trace"].update(
                local=self.extras.edition.public(),
                execution="local rotation",
            )
        return reply


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--pin", help="Required SHA256 of the local fit.json if supplied")
    p.add_argument("--device", choices=("0", "1"), default="0")
    p.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--port", type=int, default=8198)
    p.add_argument("--folder", type=Path, help="Shared language and vision checkpoint")
    p.add_argument(
        "--shelf", action="store_true", help="Enable the private book collection"
    )
    args = p.parse_args(argv)
    if not 0 <= args.port <= 65535:
        p.error("Use a valid loopback port")
    edition = Edition.open(args.checkpoint, args.pin)
    with language.open_model(
        args.device, folder=args.folder, shelf=args.shelf
    ) as model:
        writers = Writers(model, edition)
        with Room(writers, port=args.port) as room:
            # Use one detector for both interfaces.
            model._camera = room.word_detector
            room.script = interface(room.script)
            print(f"http://127.0.0.1:{room.server_port}/", flush=True)
            try:
                room.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
