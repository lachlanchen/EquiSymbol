"""Deliver the native Chinese reader's glyphs with verifiable visual origins.

The pointer is a witness for a mark. Other positions and the drawing bank can
also contribute probability. Neither the route nor the visible result certifies
that the answer to the question is true.
"""

from math import isfinite
from . import pages, placed, runtime
from equisymbol.visual_dialogue import reading


def field(value):
    """Accept the public input types without interpreting a mark as a letter."""
    value = placed.image(value)
    if isinstance(value, bytes) and not value.startswith(pages.MAGIC):
        if value.startswith(b"%PDF-"):
            raise ValueError("Give a short passage, image or strip")
        return pages.photo(value)
    if value is None:
        raise ValueError("Supply both passage and question")
    return value


def checked(result):
    report = result.report
    files = {k: v for k, v in result.files.items() if k != "reading.json"}
    if {k: pages.sha(v) for k, v in files.items()} != report["hashes"]:
        raise ArithmeticError("Changed reply assets")
    trace = report["trace"]
    n = report["length"]
    stop = report["stop"]
    if not (
        report["task"] == "compose"
        and stop in ("eos", "cap")
        and 0 <= n <= report["limit"] <= 96
        and (stop == "eos" or n == report["limit"])
        and len(trace) == n + 1
        and trace[-1]["kind"] == stop
    ):
        raise ArithmeticError("Invalid glyph or stop count")
    marks = trace[:-1]
    fields = report["fields"]
    tapes = {}
    for name in ("answer", "source", "question"):
        data = files[name + ".eqg"]
        stream = reading.opaque(data)
        boxes = (
            [s["rect"] for s in marks] if name == "answer" else fields[name]["boxes"]
        )
        runtime.verify(data, files[name + ".png"], boxes, stream)
        tapes[name] = stream.cells
    for move, glyph in zip(marks, tapes["answer"], strict=True):
        if (
            move["kind"] != "mark"
            or move["image"] != glyph.digest
            or move["op"] not in {"draw", "continue", "jump"}
            or not (
                isfinite(move["mass"])
                and 0 < move["component"] <= move["mass"] + 1e-5 <= 1.001
            )
        ):
            raise ArithmeticError("Invalid glyph decision")
        if move["op"] != "draw":
            which, i = move["field"], move["index"]
            if (
                which not in fields
                or not 0 <= i < len(tapes[which])
                or glyph != tapes[which][i]
                or move["box"] != fields[which]["boxes"][i]
            ):
                raise ArithmeticError("Copied mark differs from the pictured evidence")
    return runtime.Envelope(
        dict(
            report,
            format="EquiSymbol/NativeReply/1",
            mode="compose",
            sha256=report["hashes"],
            complete=bool(n and stop == "eos"),
        ),
        files,
    )


class Writer:
    def __init__(self, net):
        self.net = net

    def __call__(self, page, question):
        return checked(self.net.read(field(page), field(question)))


PAPER = "5e47717d11334d7009ecf31ff3ba1be9ffbbf066e26b25881f5b96e9b588b96e"


def open_writer():
    """Restore the reviewed release on CPU, independent of any companion."""
    from equisymbol.reading_on import checkpoint, pigment
    from equisymbol.quotes import verified

    def get(k, p):
        return verified("reading-paper", k, p)

    release = get("result", PAPER)
    check = get("seal", release["seal"])
    written = get("write", check["write"])
    opt = get("optical", check["optical"])
    if not (
        all(release["decision"].values())
        and check["all_verified"]
        and check["requests"] == written["requests"] == 384
        and written["audit"] == opt["audit"] == checkpoint.AUDIT
        and check["optical"] == written["optical"]
    ):
        raise ValueError("Unverified photographic writer")
    net = checkpoint.load("cpu", arm="follow")
    if net.stamp != written["model"]:
        raise ValueError("Different native model")
    return Writer(pigment.Reader(net))
