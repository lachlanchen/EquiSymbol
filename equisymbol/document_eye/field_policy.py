"""Choose a printed-field search only after testing missing words.

An unrestricted match is always a suggestion. A registered strict search
requires both a qualified edition/task and a unique optical spelling.
Only the pre-existing model and printed rasters can supply answer pixels.
"""

import json

from . import field_accept, field_station, field_directory, pages, runtime

ROOT = field_station.RELEASE.parent / "open-fields"
AUDIT = None
PROTOCOL = "a73044310f07f2f9449f16ea7dd383ca8c19aa4dc08b0cb26a7c78da7f5b7d55"


def verify(pin, reader, root=ROOT):
    def check(k, sha):
        path = root / (k + ".json")
        if (
            not sha
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size > 4 << 20
        ):
            raise ValueError("Missing open-set evidence")
        blob = path.read_bytes()
        if pages.sha(blob) != sha:
            raise ValueError("Changed open-set evidence")
        data = json.loads(blob)
        if (
            data.get("stage") != k
            or data["bindings"].get("evidence/stream-v1/open-fields/protocol.md")
            != PROTOCOL
        ):
            raise ValueError("Wrong study or stage")
        return data

    audit = check("check", pin)
    verdict = check("result", audit["result"])
    seal = check("seal", verdict["seal"])
    output = check("responses", seal["responses"])
    n = output["questions"]
    choice = verdict["decision"]
    if not (
        seal["checked"] is audit["checked"] is True
        and audit["decision"] == choice
        and audit["sources"] == seal["sources"] == output["sources"]
        and audit["seal"] == verdict["seal"]
        and audit["questions"] == n > 0
        and audit["decisions"]
        == output["delivered"]
        == seal["counts"]["decisions"]
        == 3 * n
        and output["check"] == reader
        and set(choice) == set(field_station.BOOKS)
        and all(
            isinstance(v, bool) for tasks in choice.values() for v in tasks.values()
        )
    ):
        raise ValueError("The open-set result does not cover this reader")
    return choice


class Desk:
    def __init__(self, base, pin=AUDIT):
        self.base = base
        self.pin = pin
        self.editions = base.editions
        self.choice = (
            verify(pin, base.release)
            if pin is not None
            else {row["id"]: {} for row in base.details()}
        )

    def details(self):
        return [
            dict(
                row,
                unique=[
                    task
                    for task in row["tasks"]
                    if self.choice[row["id"]].get(task) is True
                ],
            )
            for row in self.base.details()
        ]

    def __call__(self, question, *, edition, task, suggest=False):
        if (
            not isinstance(suggest, bool)
            or not isinstance(edition, str)
            or not field_station.qualified(self.base.choice, task, edition)
        ):
            raise ValueError("Choose a verified reading and edition")
        strict = self.choice[edition].get(task) is True
        if not strict and not suggest:
            # Do not silently fall back to the nearest entry in a book that may not have the word.
            return runtime.Envelope(
                dict(
                    format=field_directory.FORMAT,
                    mode=task,
                    task=task,
                    edition=edition,
                    citation=None,
                    sha256={},
                    release=self.base.release,
                    open_check=self.pin,
                    stop="empty",
                    status="suggestions_only",
                    search="off",
                    suggestion=False,
                ),
                {},
            )
        if suggest:
            out = self.base(question, edition=edition, task=task)
            out.record.update(search="agreement")
        else:
            out = field_accept.answer(
                self.base, question, edition, task, method="unique"
            )
        out.record.update(open_check=self.pin, suggestion=suggest)
        return out
