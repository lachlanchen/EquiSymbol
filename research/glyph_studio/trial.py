"""One local language model, one live browser and each qualified addition."""

import sys
from time import perf_counter

import cv2
import torch

from equisymbol.glyph_studio import profile
from research.studio_ink import cases
from research.phrase_ink.learn import signature
from research.reading_spaces import study as spacing
from research.written_numbers import study as arithmetic
from research.marked_paragraphs import study as drawings
from . import study as s
from .study import c

CAMERA = "2ba4eae5ecc3457507f19086970b6475d1513c129f3365f6a2f85425ca04bb43"


def validate(geometric, numeric, illustrated):
    scores = {}
    sources = {}
    for name, module, pin in (
        ("spaces", spacing, geometric),
        ("numbers", arithmetic, numeric),
        ("drawing", drawings, illustrated),
    ):
        report = module.read("check", pin)
        result = module.read("result", report["result"])
        scores[name] = result["decision"]
        sources[name] = pin
    source = arithmetic.read("result", arithmetic.read("check", numeric)["result"])
    current = arithmetic.read(
        "emit", arithmetic.read("reopen", source["reopen"])["emit"]
    )
    fit = {
        mode: arithmetic.read(mode, current[mode])["weights"]
        for mode in profile.WRITING
    }
    assert fit == profile.WRITING and set(fit) == {"work", "number"}
    assert profile.DRAWINGS and bool(profile.SPACES) == scores["spaces"]["application"]
    return scores, sources


def main(spaces, numbers, marks, keyboard):
    cv2.setNumThreads(1)
    t, b = s.start(
        "trial",
        c.check(s.P / "camera.json", CAMERA),
        c.check(spacing.path("check"), spaces),
        c.check(arithmetic.path("check"), numbers),
        c.check(drawings.path("check"), marks),
        s.S / "replay.py",
        s.S / "trial.py",
        s.APP / "numerals.py",
        s.S / "keyboard.py",
        c.check(s.P / "keyboard.json", keyboard),
        s.S / "individual.py",
        "tests/test_studio_shapes.py",
        c.check(
            s.P / "reopening.md",
            "c82c55bad2ce76d1116c41ee4b66b0d1c7a112868b2daced23c596c3fa93e7d1",
        ),
        "research/reading_spaces/replies.py",
        "research/answer_runs/emit.py",
        "research/written_numbers/emit.py",
        "research/marked_paragraphs/observe.py",
        s.APP / "profile.py",
        s.APP / "__init__.py",
        s.APP / "__main__.py",
        "tools/ilm-glyph-studio",
        "research/written_numbers/check.py",
        "equisymbol/written_numbers/forms.py",
        "equisymbol/reading_spaces/gap.py",
        "equisymbol/reading_spaces/vision.py",
        gpu=True,
    )
    entry = c.read(s.P / "keyboard.json", keyboard)
    assert (
        entry["verified"]
        and entry["check"] == numbers
        and entry["typed"] == entry["token_lists"] == entry["saved"] == 900
    )
    c.verify(entry["bindings"])
    decisions, sources = validate(spaces, numbers, marks)
    profile.enable()
    from . import public, replay
    from equisymbol.answer_runs import release
    from equisymbol.letter_parts import desk as latin
    from equisymbol.studio_ink import desk
    from equisymbol.glyph_studio.numerals import Studio
    from equisymbol.phrase_ink import desk as original

    files = {}
    first = s.earlier.reading.read("fit", release.FIT)
    meter = s.earlier.reading.earlier.energy.energy()
    started = perf_counter()
    private = {}
    with original.session() as engine:
        base = latin.Desk(engine)
        unit = Studio(desk.Studio(base), profile.DRAWINGS)
        base.tasks.select("reader")
        assert signature(base.standard.net) == first["terminal"]
        torch.cuda.synchronize()
        load = perf_counter() - started
        print("one body", load, flush=True)
        prior = cases.ordinary(unit)
        print("original examples", len(prior), flush=True)
        if profile.SPACES:
            private["spaces"] = replay.boundaries(unit, spaces)
            print("spacing", private["spaces"], flush=True)
        private["numbers"] = replay.calculations(unit, numbers)
        print("numbers", private["numbers"], flush=True)
        private["figures"] = replay.illustrations(unit, marks)
        print("figures", private["figures"], flush=True)
        sample = public.marks(unit, files)
        print("marks", sample["exact"], flush=True)
        work = public.calculations(unit, files)
        print("authored answers", [v["audit"] for v in work], flush=True)
        web = public.browsers(unit, files, sample["answers"], work)
        print("browser", web["requests"], flush=True)
        doc = unit.submit(cases.NOTICE[0][0], "answer", cases.NOTICE[0][1])
        assert cases.check(doc, s.earlier.QUOTE, "notice0") == prior["notice0"]
        assert base.tasks.current == "reader"
        assert signature(base.standard.net) == first["terminal"]
    complete = all(q["pass_all"] for q in private.values())
    print("all parities", complete, flush=True)
    s.close(
        "trial",
        t,
        b,
        meter,
        files,
        decisions=decisions,
        sources=sources,
        installed=dict(
            positions=profile.DRAWINGS, spaces=profile.SPACES, writing=profile.WRITING
        ),
        reader=release.FIT,
        load_s=load,
        previous=prior,
        private=private,
        authored=sample,
        calculation=work,
        web=web,
        keyboard=keyboard,
        replay=complete,
        schedule_replay=replay.audit.accepted(private),
        initial_attempt="fa69d461342fb94cc43222f4a77ce83ffee8a0fd6f5bc44259e6a3d8b3167904",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
