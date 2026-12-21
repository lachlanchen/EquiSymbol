"""Ask a short question and keep the visible replies that supported it.

python -m equisymbol.check_answer --page notice.png --text "When?" --out reading
"""

from __future__ import annotations
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import argparse
import json

from . import sightline_model as app
from .reading import file_input
from .visual_dialogue import checked_answers as checker, exchange, reading
from .visual_dialogue.shared_reader import SUFFIX


def label(cell):
    return None if cell is None else "-".join(cell)


@dataclass(frozen=True)
class Check:
    decision: checker.Decision
    replies: dict
    model: dict

    @property
    def answer(self):
        cell = self.decision.selected
        return self.replies[cell].answer if cell is not None else None

    def save(self, folder):
        """No promoted answer file on review. Always keep the full decision trace."""
        a = self.answer
        data = {}
        if a is not None:
            data["answer.eqg"] = a.displayed.payload
            data["answer.png"] = exchange.preview(a.displayed.ink)
        trace = []
        first = None
        for cell in self.decision.calls:
            turn = self.replies[cell]
            name = label(cell)
            m = turn.answer.record()
            if first is None:
                first = turn
                for k, sheet in (
                    ("page", turn.turn.page),
                    ("question", turn.turn.question),
                ):
                    data[k + ".png"] = exchange.png(sheet.picture())
                    data.update({k + "/" + n: v for n, v in sheet.assets().items()})
            answer = turn.answer
            data[f"{name}/answer.eqg"] = answer.displayed.payload
            data[f"{name}/answer.png"] = exchange.preview(answer.displayed.ink)
            rec = dict(
                setting=cell[1],
                presentation=cell[0],
                address=name,
                answer=m,
                path="readback" if turn.turn.lexical else "vision",
                positions=turn.turn.result.prompt_positions,
                witness=cell in self.decision.matches,
            )
            trace.append(rec)
        outcome = dict(
            version="checked-answers/1",
            model=self.model,
            status=self.decision.status,
            views=2 if self.decision.two_views else 1,
            note="The same model can repeat a mistake. Review the source before relying on this answer.",
            selected=label(self.decision.selected),
            text=a.text if a is not None else None,
            answer=a.record() if a is not None else None,
            calls=trace,
            files={k: sha256(v).hexdigest() for k, v in data.items()},
        )
        exchange.save(folder, outcome, data)
        return outcome


class Panel:
    """One visual backbone, two resident low-rank updates and a common lock."""

    def __init__(self, reader):
        if reader.about.get("arm") != "original":
            raise ValueError("Attach the checker to the original Sightline reader")
        self.reader = reader
        self.deltas = {}
        signatures = {}
        with reader.lock:
            for arm in checker.SETTINGS:
                self.deltas[arm], signatures[arm] = app.restore(reader, arm)
        additional = sum(
            p.numel()
            for m in self.deltas.values()
            if m is not None
            for p in m.parameters()
        )
        self.model = dict(
            base=reader.about,
            updates=signatures,
            additional_parameters=additional,
            total_parameters=reader.about["parameters"] + additional,
        )

    def ask(self, *question, page, full=False):
        """Use both channels only when every question mark can be read back.

        A photographed question keeps all of its original pixels and gets a
        separate one-view status. No guessed transcription enters the other view.
        """
        with self.reader.lock:
            sheet = self.reader.inspect(page)
            q = self.reader.compose(*question)
            s = q.lexical(self.reader.proc.tokenizer)
            if s is not None:
                q = reading.take(s + SUFFIX)
                if q.lexical(self.reader.proc.tokenizer) != s + SUFFIX:
                    raise ValueError("The complete question does not round-trip")
            replies = {}

            def read(view, arm):
                update = self.deltas[arm]
                with update.apply_to(
                    self.reader.net.model
                ) if update is not None else nullcontext():
                    reply = self.reader.photograph(
                        q, page=sheet, sight=view == "photograph", limit=32
                    )
                if reply.turn.lexical != (view == "typed"):
                    raise RuntimeError("Reading channel changed")
                replies[view, arm] = reply
                return reply.answer.record()

            selected = checker.decide(read, full=full, two_views=s is not None)
            return Check(selected, replies, self.model)


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument(
        "--page", required=True, help="Scene photo, EQG strip or saved page directory"
    )
    q = args.add_mutually_exclusive_group(required=True)
    for name in ("text", "image", "tokens", "glyphs"):
        q.add_argument("--" + name)
    args.add_argument("--out", required=True, type=Path)
    args.add_argument(
        "--full", action="store_true", help="Collect every reply, even after a decision"
    )
    args.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    args.add_argument("--folder", help="Local 8B checkpoint directory")
    opt = args.parse_args(argv)
    if opt.out.exists():
        args.error("Choose an unused output directory")
    page = file_input("--page", opt.page)
    question = next(
        file_input("--" + f, getattr(opt, f))
        for f in ("text", "image", "tokens", "glyphs")
        if getattr(opt, f) is not None
    )
    with app.opened(opt.device, opt.folder) as base:
        check = Panel(base).ask(question, page=page, full=opt.full)
        result = check.save(opt.out)
    print(
        json.dumps(
            {k: result[k] for k in ("status", "views", "text", "note", "selected")}
            | dict(calls=len(result["calls"]), output=str(opt.out)),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
