"""A book lookup and a reader that can return a whole crop or its ordered letters.

Only the key chosen by the visual title reader is sent to the book. The shared
language model sees the printed page, printed question and valid actions. Text
which is supplied when a source is typeset is used solely in the actuator.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from . import (
    columns,
    field_alphabet as motor,
    focus,
    ink_writer,
    inline,
    library,
    page_alphabet,
    subject,
    verified,
    verify_name,
)


def locator():
    data = verified.RELEASE.read_bytes()
    release = json.loads(data)
    if sha256(data).hexdigest() != verified.DECISION or not release["accepted"]:
        raise ValueError("Changed whole-title rule")
    results = focus.verified("result.json", verified.DIAGNOSIS)
    if release["fit"] != results["fit"]:
        raise ValueError("Different point estimator")
    learned = focus.verified("fit.json", results["fit"])
    definitions = focus.verified("alphabet.json", learned["alphabet"])
    return subject.Locator.restore(learned["weights"], definitions["shapes"], "cpu")


def propose(net, proc, plane):
    (title,) = ink_writer.write(
        net, [columns.query(proc, plane)], limit=columns.MAX_TITLE
    )
    return title


def check(reader, photo, title):
    pos = reader.read(photo)
    evidence = verify_name.choose(
        photo, title.text, title.complete, pos.match.title if pos.match else None
    )
    point = verified.EvidencePoint(
        pos.where, pos.box, pos.crop, pos.match, title.text, title.complete, evidence
    )
    return point, point.title if evidence.route == "point" else title


@dataclass(frozen=True)
class Writer:
    model: object
    codes: motor.Frame
    method: str

    @classmethod
    def restore(cls, net, proc, path, expected, method="ink"):
        from safetensors.torch import load

        raw = Path(path).read_bytes()
        if not expected or sha256(raw).hexdigest() != expected:
            raise ValueError("Corrupt quotation weights")
        if method not in motor.MODES:
            raise ValueError("Unknown field coordinates")
        inline.ports().check(proc)
        model = page_alphabet.Writer(net, "page")
        model.load_state_dict(load(raw), strict=True)
        model.eval().requires_grad_(False).to(net.lm_head.weight.device)
        return cls(model, motor.Frame(model, net.lm_head), method)

    def prepare(self, net, proc, plane, table):
        bank = motor.Bank.open(table)
        photo = library.photograph(proc, table)
        state = motor.start(net, proc, table, photo, plane, self.model.frame)
        return bank, state

    def write(self, net, bank, state, **options):
        return motor.generate(
            net, self.model, self.codes, bank, state, self.method, **options
        )

    def read(self, net, proc, book, eye, picture, plane, **options):
        heading = propose(net, proc, plane)
        point, title = check(eye, picture, heading)
        table, status = library.read_page(book, title)
        answer = None
        if table is not None:
            answer = self.write(net, *self.prepare(net, proc, plane, table), **options)
        return point, title, table, status, answer
