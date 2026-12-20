"""Read the question visually, select an alphabet and return the actual marks."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from . import choice, plates

ROOT = Path(__file__).resolve().parents[2] / "evidence/stream-v1/answer-choice"


@dataclass(frozen=True)
class Reply:
    decision: dict
    output: object

    @property
    def packet(self):
        if self.decision["action"] == "write":
            return self.output.answer.displayed
        return self.output.reply.packet if self.output.reply is not None else None


class Reader:
    def __init__(self, library, head, *, recommended=False):
        if library is None or library.writer is None:
            raise ValueError("Use the illustrated and inline writers together")
        self.library = library
        self.model = library.model
        self.head = head
        self.about = dict(
            weights=head.checksum,
            parameters=int(head.head.size),
            recommended=recommended,
        )

    @classmethod
    def load(cls, library, expected=None):
        result = json.loads((ROOT / "result.json").read_bytes())
        weights = (ROOT / "fit.json").read_bytes()
        if result["trained"] != sha256(weights).hexdigest():
            raise ValueError("Different assessment")
        fit = json.loads(weights)
        if fit["model"]["base"] != library.model.about["base"]:
            raise ValueError("Wrong visual backbone")
        if expected is not None and expected != fit["weights"]:
            raise ValueError("Unrecognized answer alphabet")
        return cls(
            library,
            choice.Choice.load(fit["weights"]),
            recommended=result["eligible"] is True,
        )

    def choose(self, question, source=None):
        start = perf_counter()
        decision = self.head.select(self.model, question)
        action = decision["action"]
        if action not in choice.ACTIONS:
            raise ValueError("Unknown answer alphabet")
        where = (
            "ask" if action == "write" else ("scan" if source is not None else "book")
        )
        return dict(**decision, operation=where, elapsed=perf_counter() - start)

    def ask(self, question, *, page=None, limit=192):
        with self.model.stream(page, reuse=False) as turn:
            decision = self.choose(question, turn.source)
            op = decision["operation"]
            mixed = decision["action"] == "compose"
            if op == "ask":
                out = turn.write(question, limit=limit)
            elif op == "scan":
                out = plates.quote(self.library, turn.source, question, mixed=mixed)
            else:
                out = self.library.consult(question, mixed=mixed)
            return Reply(decision, out)
