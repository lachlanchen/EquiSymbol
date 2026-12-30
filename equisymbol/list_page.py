"""Read a list of quotations with the local visual reader on one CPU.

Report the list optimized for useful parts and the most probable complete
set from the same observation. Each answer links back to the original ink.
"""

from dataclasses import dataclass
from html import escape
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import page_packets as io
from .document_eye import notice
from .visual_dialogue import print_run
from radial.stream_folio import png


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {
    "camera": "53588d278a7c1262b1c00baf21f1875e941776ff21e567a57cf2a6ea2bb0c0de",
    "joint": "4044446e1f9158e5a0a263e7513466dfc2c039b4a672596680b24ec6ba601bf8",
    "model": "e8e6ac8fd84e29b935cd93569a72bb4beaddd7fc0287701a26b15f555169410a",
}
RULES = ("parts", "mode")


def load():
    """Restore only the visual reader. No external writer or network request."""
    import torch
    from .set_reader import Reader

    torch.set_num_threads(1)
    return Reader.restore(
        ROOT / ".local/stream-v1/answer-sets/pooled.safetensors",
        expected=WEIGHTS["model"],
        joint=WEIGHTS["joint"],
        camera=WEIGHTS["camera"],
        device="cpu",
        graphs=False,
    )


@dataclass(frozen=True)
class Lists:
    record: dict
    files: dict

    def summary(self, rule="parts"):
        names = self.record["decisions"][rule]
        return [
            dict(
                item=n,
                proposed=self.record["items"][n]["answer"]["text"],
                start=self.record["items"][n]["start"],
                stop=self.record["items"][n]["stop"],
            )
            for n in names
        ]

    def save(self, path):
        """Publish all the ink, coordinates and self-contained report together."""
        path = Path(path)
        if path.exists() or path.is_symlink():
            raise FileExistsError("Choose a new output directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as base:
            stage = Path(base) / "reading"
            stage.mkdir(mode=0o700)
            io.material(stage, self.files)
            info = (
                json.dumps(self.record, ensure_ascii=False, allow_nan=False, indent=2)
                + "\n"
            )
            io.material(
                stage,
                {
                    "index.html": view(self.record).encode(),
                    "reading.json": info.encode(),
                },
            )
            if path.exists() or path.is_symlink():
                raise FileExistsError("Choose a new output directory")
            stage.rename(path)


def read(net, page, question):
    """Inputs can be text, token ID lists, anonymous strips or a pair of pictures."""
    from .list_reader import decode

    before = perf_counter()
    left, source = io.value(page, 4096)
    right, prompt = io.value(question, 256)
    answer = net.ask(source, prompt)
    decision = decode(answer)
    return export(answer, decision, (left, right), before)


def export(state, decision, inputs, start):
    obs = state.observation
    field = obs.original
    n = state.page
    keep = {}
    boxes = field.region(0, n)
    page = io.packet(
        "page",
        keep,
        field.stream(0, n),
        photo=None if boxes is None else field.original,
        boxes=boxes,
    )
    question = io.packet("question", keep, obs.question)
    if question["marks"] != state.prompt or page["marks"] != n:
        raise ArithmeticError("Incomplete question or page")
    sizes = decision.policy.sizes
    count = max(sizes[k] for k in RULES)
    if min(sizes[k] for k in RULES) < 0 or count > len(decision.answers):
        raise ArithmeticError("Invalid number of quotations")
    items = {}
    # Both actions take a prefix of one ranking. Write their union once,
    # then display each action in reading order.
    for j, a in enumerate(decision.answers[:count]):
        left, right = a.left, a.right
        if not (
            0 <= left < right <= n
            and right - left <= 96
            and a.source == field.stream(left, right)
            and a.visible == field.stream(left, right, proposed=True)
        ):
            raise ArithmeticError("Reply does not match the page")
        name = f"item-{j+1:04d}"
        raw = io.packet(name + "-source", keep, a.source)
        display = io.packet(name + "-answer", keep, a.visible)
        region = page["boxes"][left:right]
        if a.boxes is not None and [list(map(int, b)) for b in a.boxes] != region:
            raise ArithmeticError("Wrong page boxes")
        start_at, end_at = max(0, left - 32), min(n, right + 32)
        context, marks = print_run.proof(field.stream(start_at, end_at))
        highlight = png(
            notice.leaf.marked(context, marks[left - start_at : right - start_at])
        )
        keep[name + "-context.png"] = highlight
        items[name] = dict(
            start=left,
            stop=right,
            rank=j + 1,
            probability=float(a.probability),
            context=[start_at, end_at],
            preview=io.digest(highlight),
            source=raw,
            answer=display,
        )
    selected = {
        k: sorted(
            [t for t, z in items.items() if z["rank"] <= sizes[k]],
            key=lambda t: (items[t]["start"], items[t]["stop"]),
        )
        for k in RULES
    }
    for k in RULES:
        if [(items[t]["start"], items[t]["stop"]) for t in selected[k]] != [
            (a.left, a.right) for a in decision.select(k)
        ]:
            raise ArithmeticError("List order changed")
    result = dict(
        format="EquiSymbol/Lists/1",
        weights=dict(WEIGHTS),
        channels=list(inputs),
        page=page,
        question=question,
        decisions=selected,
        items=items,
        offsets="zero_based_end_exclusive",
        estimates=dict(
            expected_count=float(decision.policy.mean),
            expected_part_f1={
                k: float(decision.policy.utility[sizes[k]]) for k in RULES
            },
        ),
        wall_s=perf_counter() - start,
    )
    return Lists(result, keep)


SHEET = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'self' file:">
<title>Page quotations · EquiSymbol</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;padding:2rem clamp(16px,4vw,54px);max-width:1080px;background:#f3f5f4;color:#142f36;
font:16px/1.5 system-ui,sans-serif}
h1{font:500 clamp(2rem,5vw,3.1rem)/1.1 Georgia,serif;margin:.3em 0}
h2{font:500 1.55rem/1.2 Georgia,serif;margin:1.2em 0 .5em}
p{margin:.45em 0}
a{color:#07565c;text-decoration-thickness:1px;text-underline-offset:3px}
small,header{font-size:.78rem;letter-spacing:.08em;font-weight:600;color:#235c65}
section,details{border:1px solid #ccd9d7;border-radius:12px;margin:1rem 0;padding:1rem;background:white}
summary{cursor:pointer;font-weight:600}
img{display:block;max-width:100%;height:auto;margin:.6rem 0}
main{margin:1.8rem auto}
article{margin:.6rem 0;padding:1rem;border-top:1px solid #dae1df;background:white;break-inside:avoid}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid>div{min-width:0}
.word{overflow-wrap:anywhere;font-size:1.2rem;font-weight:600;color:#162d3d;white-space:pre-wrap}
.addr{color:#52636b;font-variant-numeric:tabular-nums;margin-bottom:.7em}
input[type=radio]{position:absolute;opacity:0;width:1px;height:1px}
label{display:inline-block;text-align:center;font-weight:600;background:#e3eaea;color:#294549;
padding:.75rem 1rem;border-radius:8px;cursor:pointer;margin:4px 0}
input:checked+label{background:#155760;color:white}
input:focus-visible+label{outline:3px solid #be723a;outline-offset:3px}
#parts:checked~#mode-result,#mode:checked~#parts-result{display:none}
@media(max-width:580px){.grid{grid-template-columns:1fr}article,section,details{padding:12px}label{font-size:14px;padding:.6rem .7rem}}
</style><body>
<header>EQUISYMBOL &nbsp; / &nbsp; VISUAL READING</header>
<h1>Quotations from one page</h1>
<p>Check each reading against the original marks. Both lists are model estimates. Either can miss names or include a wrong phrase.</p>"""


def _show(name, item):
    left, right = item["start"], item["stop"]
    word = item["answer"]["text"]
    label = escape(word) if word is not None else "Unencoded marks"
    return f"""<article><div class="addr">Marks {left+1}–{right} · Rank {item['rank']}</div>
<div class="word" dir="auto">{label}</div>
<div class="grid">
<div><small>AS PRINTED</small><img src="{name}-source.png" alt="Actual source marks">
<a href="{name}-source.eqg" download>Source glyphs</a></div>
<div><small>MODEL READING</small><img src="{name}-answer.png" alt="Proposed glyphs">
<a href="{name}-answer.eqg" download>Answer glyphs</a></div>
</div><p><small>IN CONTEXT</small></p>
<a href="{name}-context.png"><img src="{name}-context.png" alt="Quotation highlighted among surrounding marks"></a>
</article>"""


def view(record):
    chunks = [
        SHEET,
        """<section><small>QUESTION</small><a href="question.png"><img src="question.png" alt="Question marks"></a>
<a href="question.eqg" download>Question glyphs</a></section>
<details><summary>Original page</summary>
<a href="page.png"><img src="page.png" alt="Page as read"></a>
<a href="page.eqg" download>Page glyphs</a></details>
<main>""",
    ]
    groups = record["decisions"]
    for k, title in (("parts", "Useful parts"), ("mode", "Most likely set")):
        chunks.append(
            f'<input type="radio" id="{k}" name="reading" aria-controls="{k}-result" {"checked" if k=="parts" else ""}>'
            f'<label for="{k}">{title} · {len(groups[k])}</label> '
        )
    for k, title in (
        ("parts", "Balancing correct and missing items"),
        ("mode", "Choosing one complete set"),
    ):
        chunks.append(f'<div id="{k}-result"><h2>{title}</h2>')
        if not groups[k]:
            chunks.append(
                "<p>No quotation selected. An empty list does not establish that the page lacks an answer.</p>"
            )
        chunks.extend(_show(name, record["items"][name]) for name in groups[k])
        chunks.append("</div>")
    chunks.append(
        '</main><footer>In page order · <a href="reading.json">Coordinates and both readings</a></footer></body></html>'
    )
    return "".join(chunks)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    paper = p.add_mutually_exclusive_group(required=True)
    paper.add_argument(
        "--page", type=Path, help="Page image, .txt, .eqg, .eqp or token list in .json"
    )
    paper.add_argument("--passage", help="Passage as text")
    q = p.add_mutually_exclusive_group(required=True)
    q.add_argument("--ask", help="Question as text")
    q.add_argument(
        "--read", type=Path, help="Question file in any supported page format"
    )
    p.add_argument(
        "--out",
        type=Path,
        help="New local directory for the offline report and both sets of glyphs",
    )
    a = p.parse_args(argv)
    try:
        os.umask(0o077)
        if a.out and (a.out.is_symlink() or a.out.exists()):
            raise FileExistsError("Choose a new output directory")
        source = io.blob(a.page) if a.page is not None else a.passage
        question = io.blob(a.read) if a.read is not None else a.ask
        result = read(load(), source, question)
        if a.out:
            result.save(a.out)
        print(
            json.dumps(
                {k: result.summary(k) for k in RULES},
                ensure_ascii=False,
                allow_nan=False,
            )
        )
    except (OSError, ValueError, ArithmeticError) as exc:
        p.exit(2, f"Cannot read list. {exc}\n")


if __name__ == "__main__":
    main()
