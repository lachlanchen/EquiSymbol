"""Check an automatic paragraph against the already sealed mixed decisions."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile

import cv2
import torch
from equisymbol.glyph_studio import profile
from research.visual_dialogue import common as c
from . import study as s

SPEC = "c2c084068e8bab0d2170e695664e84ea9908f5ce991adbbf57926b6dc51138cc"


def review(engine, result):
    from . import write, print_pages, read, grade, examples
    from research.glyph_studio.examples import picture

    records = list(s.rows(s.read("write", result["write"]), write.ROWS))
    pages = list(s.rows(s.read("read", result["read"]), read.DATA))
    src = s.read("print", result["source"])
    requests = list(s.rows(src, print_pages.HELD))
    grades = list(s.rows(result, grade.DETAIL))
    langs = Counter()
    n = 0
    same = Counter()
    count = Counter()
    with ZipFile(s.file(src, print_pages.DRAW)) as z:
        for i, g in enumerate(grades):
            lang = g["lang"]
            if langs[lang] >= 2:
                continue
            langs[lang] += 1
            for t in [2 * i, 2 * i + 1]:
                a = requests[t]
                image = picture(print_pages.compose.get(z, a["photo"]))
                for j, q in enumerate(a["asks"]):
                    key = 2 * t + j
                    prior = records[key]
                    selected = prior["arms"]["change"]
                    n += 1
                    try:
                        res = engine.submit(image, "answer", q)
                    except ValueError as e:
                        if prior["status"] not in ("width", "camera"):
                            raise
                        count["unavailable"] += 1
                        if (
                            prior["status"] == "width"
                            and str(e)
                            != "Too many visual groups for a complete page and question"
                        ):
                            raise
                        same["unavailable"] += 1
                        continue
                    assert prior["status"] == "complete"
                    identity = examples.identity(res)
                    expected = dict(
                        page=prior["page"],
                        question=prior["question"],
                        answer=selected["packet"],
                        citation=selected["quote"],
                        status=selected["status"],
                        stop=selected["stop"],
                        bound=selected["interval"],
                        route="select"
                        if prior["gates"]["change"]["index"] is not None
                        else "write",
                    )
                    for k, val in expected.items():
                        count[k] += 1
                        same[k] += int(identity[k] == val)
                    for k, actual, want in (
                        (
                            "drawing_positions",
                            res.report["candidates"],
                            pages[t]["positions"],
                        ),
                        (
                            "script",
                            res.report["reader"],
                            "strokes" if pages[t]["route"] == "zh" else "letters",
                        ),
                        (
                            "mode",
                            res.report["scores"]["index"],
                            prior["gates"]["change"]["index"],
                        ),
                    ):
                        count[k] += 1
                        same[k] += int(actual == want)
    assert len(langs) == 4 and n == 32 and count["page"] + count["unavailable"] == n
    return dict(
        articles=langs,
        requests=n,
        fields=count,
        matches=same,
        all_same=dict(same) == dict(count),
    )


def main(pin, control):
    from research.illustrated_port import build as clean
    from research.studio_ink import cases
    from research.phrase_ink.learn import signature

    cv2.setNumThreads(1)
    profile.enable()
    from equisymbol.glyph_studio.illustrated import Studio
    from equisymbol.studio_ink import desk
    from equisymbol.mixed_quotes import release, studio
    from equisymbol.letter_parts import desk as latin
    from equisymbol.phrase_ink import desk as original
    from . import examples, write, reopen

    t, b = s.begin(
        "application",
        *reopen.CODE,
        s.R / "application.py",
        s.R / "examples.py",
        s.R / "grade.py",
        s.R / "check.py",
        c.check(s.A / "application.md", SPEC),
        c.check(s.path("check"), pin),
        c.check(clean.E / "check.json", control),
        *sorted(s.E.glob("*.py")),
        s.E / "paragraph.js",
        "tools/ilm-paragraph",
        "research/glyph_studio/public.py",
        "research/illustrated_port/build.py",
        gpu=True,
    )
    assessment = s.read("check", pin)
    scores = s.read("result", assessment["result"])
    earlier = c.read(clean.E / "check.json", control)
    assert (
        earlier["verified"]
        and earlier["stage"] == "check"
        and earlier["installed"]["external_checked"]
    )
    trial = c.read(clean.TRIAL / "trial.json", earlier["trial"])
    c.verify(trial["bindings"])
    # The installed edition reproduces each schedule separately. Four outputs
    # differ across batch shapes. Preserve those differences in this record.
    assert trial["verified"] and trial["schedule_replay"]
    assert profile.DRAWINGS == trial["installed"]["positions"]
    assert trial["private"]["figures"]["pass_all"]
    assert trial["private"]["figures"]["shape"]["same_across_shapes"] == 16
    terminal = s.read("write", scores["write"])
    learned = s.read("fit", terminal["fit"])
    teaching = s.read("teach", learned["teach"])
    assert release.CHOICE == learned["files"]["change.npz"]
    assert release.SCRIPT == teaching["files"]["script.npz"]
    assert assessment["decision"]["recommend"] == release.RECOMMENDED
    board = write.prior.original.earlier.energy.energy()
    torch.cuda.set_per_process_memory_fraction(
        min(0.9, (18 << 30) / torch.cuda.get_device_properties(0).total_memory)
    )
    start = perf_counter()
    assets = {}
    with original.session() as engine:
        base = latin.Desk(engine)
        base.tasks.select("reader")
        model = studio.Paragraph(Studio(desk.Studio(base), profile.DRAWINGS))
        torch.cuda.synchronize()
        load = perf_counter() - start
        status = signature(base.standard.net)
        print("loaded", load, flush=True)
        replay = review(model, scores)
        print("replay", replay, flush=True)
        rows, signs = examples.demo(model, assets)
        print("authored", [r["exact"] for r in rows], flush=True)
        web = examples.browsers(model, assets, signs)
        for m in ["translate", "work"]:
            result = model.submit(
                "A library has 3 boxes with 5 books in each box. How many books are there?",
                m,
                layout="rows",
            )
            examples.typed_check(result)
        notice = model.submit(
            cases.NOTICE[0][0], "answer", cases.NOTICE[0][1], layout="rows"
        )
        assert (
            cases.check(notice, examples.study.QUOTE, "notice0")
            == trial["previous"]["notice0"]
        )
        assert base.tasks.current == "reader" and status == signature(base.standard.net)
    clock = perf_counter() - start
    assert sum(len(v) for v in assets.values()) < 512 << 20 and clock < 2700
    files = {}
    for name, raw in assets.items():
        assert s.Path(name).name == name and name.endswith((".png", ".eqr"))
        files[name] = c.install(s.A / "examples" / name, lambda f: f.write(raw))
    exact = sum(int(v["exact"]) for v in rows)
    repeated = sum(int(v["repeat"]) for v in rows)
    s.finish(
        "application",
        t,
        b,
        prior_schedule=trial["schedule_replay"],
        prior_cross_shape=trial["replay"],
        board=board,
        check=pin,
        earlier=control,
        load_s=load,
        elapsed=clock,
        replay=replay,
        web=web,
        assets=files,
        notices=rows,
        exact=exact,
        repeated=repeated,
        eligible=release.RECOMMENDED and repeated == 8 and replay["all_same"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
