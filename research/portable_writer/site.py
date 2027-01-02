"""Embed the selected model in a single offline document for local testing."""

from pathlib import Path
import sys
from equisymbol.portable_writer import application
from research.open_reading import reserve, site
from research.coherent_reading import site as joined
from . import study as s
from .study import c

NOTE = "The library closes at six on Sunday. Please return your books before then."
NAME = "Ink-Desk.html"
EXAMPLE = "printed-note.png"


def credits(ex, decision):
    all_ = joined.CREDIT if ex["joint"] else site.CREDIT
    note = """Ink Desk · EquiSymbol

The reading model selects a range of glyphs that occur in the original.
The writing model generates Chinese marks from short English passages.
Check the original. Both actions can give plausible but incorrect answers.
The saved stream keeps anonymous crops as pictures.
No external translation service participates.

The writer adapts Helsinki-NLP OPUS-MT English to Chinese, revision
408d9bc410a388e1d9aef112a2daba955b945255, with a new English input table
and an alphabet of output images. Training uses News Commentary v18,
TED2020 and OPUS-100 bilingual text. The document check uses held English
to simplified Chinese WMT24++ post-edits. The print button supplies a new
English example written for this interface. No answer is included.

Use for private evaluation only. Do not redistribute training data.
"""
    if not decision["pending_application"]:
        note += "The current experimental translation has not passed the full application criteria.\n"
    if not (decision["coverage"] and decision["interaction"]):
        note += "Results on screenshots are insufficient for a reliability claim.\n"
    note += (
        f'\nReader file · {ex["base"]["sha"]}\nWriter file · {ex["writer"]["sha"]}\n'
    )
    return note + "\n" + "\n\n".join(p.read_text().rstrip() for p in all_) + "\n"


def main(pin):
    result = s.read("audit", pin)
    ex = s.read("export", result["export"])
    credit = joined.CREDIT if ex["joint"] else site.CREDIT
    t, b = s.begin(
        "site",
        c.check(s.path("audit"), pin),
        s.R / "site.py",
        s.R / "session.py",
        s.E / "application.py",
        *(p.resolve().relative_to(Path.cwd()) for p in application.FILES),
        *credit,
        "research/open_reading/reserve.py",
        "research/coherent_reading/site.py",
        "research/open_reading/site.py",
    )
    sample = reserve.print_page(NOTE, "en")
    from .session import program

    machine = application.joined(program(ex), s.spec(ex), ex["cut"])
    notices = credits(ex, result["decision"])
    frame = application.header(machine, sample, notices, ex["cut"] is not None)
    eye = s.base(ex)
    press = s.file(ex, s.PACKAGE)
    files = {EXAMPLE: s.save(EXAMPLE, sample)}
    files[NAME] = c.install(
        s.W / NAME, lambda f: application.merge(f, frame, eye, press)
    )

    def size(f):
        return f.stat().st_size

    stats = dict(
        html=size(s.W / NAME),
        reader=size(eye),
        writer=size(press),
        worker=len(machine.encode()),
        payload=size(eye) + size(press),
    )
    assert stats["html"] < 225 << 20
    print(stats, flush=True)
    s.finish(
        "site",
        t,
        b,
        files=files,
        audit=pin,
        export=result["export"],
        offline=NAME,
        bytes=stats,
        notices=c.digest(notices),
        example=NOTE,
        decision=result["decision"],
        worker=c.digest(machine),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
