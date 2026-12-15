"""Return visual selections on two authored role reversals. Scores on these examples are descriptive."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256

import torch
from PIL import Image

from radial.form_ink import text_folio
from radial.stream_glance_reader import Reader
from research import grade_stream_anchors as grade
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write, read

run = grade.run
SHIFT = "8c4d3ca54d4798491efd495e1fdfc5bf231e46aa7180fb623eb270ddf1695e1a"
DEST = run.PUBLIC / "examples"


def examples():
    for language, names in (("zh", ("小明", "小红")), ("en", ("Tom", "Lee"))):
        for reversal, letters in enumerate(("水山", "山水")):
            a, b = letters
            if language == "zh":
                page = f"小明在纸上写了{a}。小红在纸上写了{b}。"
            else:
                page = f"Tom wrote {a} on the board. Lee wrote {b} on the board."
            for j, name in enumerate(names):
                question = (
                    f"{name}在纸上写了哪个字？"
                    if language == "zh"
                    else f"What did {name} write on the board?"
                )
                yield language, reversal, j, question, page, page.index(letters[j])


def save_strip(folder, folio):
    assert len(folio) and folio == folio.strip_labels()
    width = sum(c.width for c in folio.cells)
    im = Image.new("RGBA", (width, 32))
    pos = 0
    for c in folio.cells:
        assert c.height == 32
        im.paste(c.original(), (pos, 0))
        pos += c.width
    name = sha256(im.tobytes()).hexdigest() + ".png"
    if not (folder / name).exists():
        im.save(folder / name)
    with Image.open(folder / name) as saved:
        assert saved.size == im.size and saved.tobytes() == im.tobytes()
    return name


@torch.inference_mode()
def compare(nets, folder):
    cases = []
    seen = set()
    with ZipFile(folder / "packets.zip", "x", compression=ZIP_DEFLATED) as z:
        for lang, swap, index, question, page, gold in examples():
            q, p = map(text_folio, (question, page))
            assert q.strip_labels() == q and p.strip_labels() == p
            outputs = {}
            for name, net in nets.items():
                blocks = run.bands(net, net.observe([(q, p)]), len(q), [(0, len(p))], False)
                choice = run.select(blocks, len(q), p)
                result = run.views.answer(choice, p.cells, z, seen)
                left, right = result["left"], result["right"]
                surface = page[left:right]
                assert text_folio(surface) == choice.visual
                outputs[name] = dict(
                    **result,
                    display=surface,
                    file=save_strip(folder, choice.visual),
                    correct=(left, right) == (gold, gold + 1),
                )
            cases.append(
                dict(
                    lang=lang,
                    swap=swap,
                    index=index,
                    question=question,
                    page=page,
                    question_png=save_strip(folder, q),
                    page_png=save_strip(folder, p),
                    expected_left=gold,
                    arms=outputs,
                )
            )
    scores = {}
    for lang in ("zh", "en"):
        group = [r for r in cases if r["lang"] == lang]
        assert len(group) == 4
        scores[lang] = {}
        for name in nets:
            arms = [r["arms"][name] for r in group]
            scores[lang][name] = dict(
                correct=sum(a["correct"] for a in arms),
                both=sum(arms[j]["correct"] and arms[j + 1]["correct"] for j in (0, 2)),
                changed=sum(arms[j]["picture"] != arms[j + 1]["picture"] for j in (0, 2)),
            )
    return dict(cases=cases, scores=scores, files={p.name: sha(p) for p in sorted(folder.iterdir())})


def main(pin, score):
    if not __debug__ or DEST.exists() or not score or sha(grade.RESULT) != score:
        raise ValueError("New example release with an authenticated primary assessment required")
    cg = cpu()
    start = perf_counter()
    results = read(grade.RESULT)
    assert results["freeze"] == pin == sha(run.FREEZE)
    bindings = read(run.FREEZE)["bindings"]
    assert bindings == run.authenticate(**bindings["pins"])
    run.base.previous.fit.data.lens.numerical()
    nets = run.readers(bindings, "cpu")
    nets["more"] = run.data.control.load("more", results["more"], device="cpu")
    nets["pages"] = run.base.whole.load(run.base.PAGES, device="cpu")
    nets["shift"] = Reader.load("shift", SHIFT, device="cpu")
    with TemporaryDirectory(dir=run.PUBLIC) as tmp:
        folder = Path(tmp)
        report = compare(nets, folder)
        write(
            folder / "result.json",
            dict(
                **report,
                freeze=pin,
                score=score,
                shift=SHIFT,
                source=sha(__file__),
                seconds=perf_counter() - start,
                cost=receipt(cg, start),
            ),
        )
        folder.rename(DEST)
    print(sha(DEST / "result.json"), report["scores"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
