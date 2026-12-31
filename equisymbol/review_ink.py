"""Read an uncut page and preserve both the proposed marks and the ink behind them."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from . import ink_confidence as quality

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".local/stream-v1"
WEIGHTS = PRIVATE / "page-memory/page/model.json"
READER = "f5d6c028b4362f286f75af9a8726e4b51f4e8af824aaa7afd7d380bc212fb7aa"
ESTIMATE = PRIVATE / "ink-confidence/confidence.json"
CAN_READ = (
    "Check the selected marks against the page. Estimated confidence can be wrong."
)
SCOPE = "The estimate applies to English document questions with a short answer in the scan."


def value(x):
    from radial.stream_folio import Folio
    from .scan_plane import picture_query
    from .page_packets import Carrier, lexicon

    if isinstance(x, Path):
        if x.stat().st_size > 16 << 20:
            raise ValueError("Supply a smaller question")
        x = x.read_bytes()
    if isinstance(x, bytes):
        reply = Carrier.receive(lexicon(), x)
        if reply.corrections:
            raise ValueError("A question glyph needs correction")
        x = reply.ink
    if isinstance(x, str):
        if len(x) > 4096:
            raise ValueError("Use a short question")
        x = Folio(tuple(picture_query(x)))
    if not isinstance(x, Folio) or not 0 < len(x) <= 861:
        raise ValueError(
            "Supply a question of 1 to 861 marks, as text, visible cells or EQG"
        )
    return x.strip_labels()


def propose(scores, native):
    return (
        native["status"] == "ok"
        and native["camera"] == "scan"
        and native["stop"] == "interval"
        and scores["ink"] >= quality.THRESHOLD
    )


def score_page(net, calibration, source, question):
    from .field_system import View

    if not isinstance(source, bytes) or not 0 < len(source) <= 64 << 20:
        raise ValueError("Supply one uncut image within 64 MiB")
    query = value(question)
    view = net.route(source)
    if view.camera not in ("scan", "lines"):
        raise ValueError("Use an original scan for this estimate")
    signals = None
    if view.camera == "scan":
        page = net.scans.prepare(source)
        if not page.failure:
            signals = quality.Signals.open(page.page, page.words)
        view = View("scan", page, view.logit)
    answer = net.read_view(query, view)
    scores = quality.assess(calibration, answer, signals)
    return query, answer, scores


def proof(raw, report, strips, files):
    from html import escape
    from . import scan_review as view

    photo, size = view.preview(raw)
    files["page.jpg"] = photo
    a = report["proposed"]
    reference = a["camera"] == "scan" and a["status"] == "ok"
    bounds = view.coordinates(a.get("locations"), size) if reference else ""
    p = report["scores"]["ink"]
    note = (
        "Above the study threshold"
        if p > 0.8
        else "At the study threshold"
        if p == 0.8
        else "Below the study threshold"
    )
    detail = (
        f"<b>{p:.1%}</b> estimated chance of an exact answer<br>{note} of 80%"
        if reference
        else "No estimate for this reading. Please check the page."
    )
    spelling = strips.get("answer", {}).get("text")
    if spelling is None:
        spelling = (
            "Some marks have no spelling."
            if "answer" in strips
            else "No passage returned."
        )
    question = strips["question"]["text"]
    prompt = (
        f"<h2>{escape(question)}</h2>"
        if question
        else '<div class="ink"><img alt="Question marks" src="question.png"></div>'
    )
    cuts = []
    for key, name in (("source", "Original marks"), ("answer", "Reader’s marks")):
        if key in strips:
            cuts.append(
                f'<p class="kicker">{name}</p><div class="ink"><a href="{key}.png"><img src="{key}.png" alt="{name}"></a></div>'
                f'<p class="download"><a href="{key}.eqg" download>Save {name.lower()} as EQG</a></p>'
            )
    policy = "default-src 'none'; style-src 'unsafe-inline'; img-src 'self' file:; base-uri 'none'; form-action 'none'"
    markup = f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{policy}">
<title>Check the quotation · EquiSymbol</title>
<style>{view.STYLES}
.download {{font-size:14px; margin:-10px 0 18px}}
.note a {{display:inline-block; padding:3px 0}}
.map:focus-visible {{outline:3px solid #18594f}}
</style>
<main>
<header><p class="kicker">EquiSymbol &nbsp; / &nbsp; Document reader</p>
<h1>Check the quotation</h1><p>{escape(report["notice"])}</p></header>
<section>{prompt}<div class="columns">
<div>
<p class="kicker">Proposed spelling</p>
<p class="answer">{escape(spelling)}</p>
{"".join(cuts)}
<p class="warn">{detail}</p>
<p class="note">{escape(report["scope"])} This estimate is experimental.</p>
</div>
<div><p class="kicker">Page{ " · selection in amber" if bounds else "" }</p>
<a class="map" href="page.jpg"><img alt="Page preview" src="page.jpg">{bounds}</a>
<p class="note">Open the page for a closer look.</p></div>
</div></section>
<footer><a download href="question.eqg">Question as EQG</a> &nbsp;·&nbsp;
<a href="result.json">Coordinates and scores</a></footer>
</main></html>"""
    files["index.html"] = markup.encode("utf8")


def export(directory, query, answer, report, raw):
    from .page_packets import material, packet

    files = {}
    strips = {"question": packet("question", files, query)}
    if answer["status"] == "ok":
        if (
            not len(answer["visual"])
            == len(answer["original"])
            == answer["end"] - answer["start"]
        ):
            raise ValueError("The answer lost its source")
        for k, target in (("original", "source"), ("visual", "answer")):
            strips[target] = packet(target, files, answer[k].strip_labels())
        if "codes" in answer:
            import numpy as np
            from .scan_plane import terminal

            codes = answer["codes"]
            if terminal(codes) != answer["text"]:
                raise ValueError("Answer codes disagree with the proposed spelling")
            files["answer.signs"] = np.packbits(
                codes.cpu().numpy() > 0, axis=1, bitorder="big"
            ).tobytes()
    proof(raw, report, strips, files)
    receipt = dict(
        **report,
        strips=strips,
        files={name: sha256(data).hexdigest() for name, data in files.items()},
    )
    files["result.json"] = (
        json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    material(directory, files)
    return receipt


@dataclass
class Reader:
    network: object
    models: dict
    stamp: str

    @classmethod
    def load(cls, sha256, device="cpu"):
        from .whole_page import Reader as Page

        models = quality.restore(ESTIMATE, sha256, READER)
        net = Page.load(WEIGHTS, READER, device=device, capture=True)
        return cls(net, models, sha256)

    def read(self, source, question, directory):
        import torch

        started = perf_counter()
        with torch.inference_mode():
            query, answer, scores = score_page(
                self.network, self.models, source, question
            )
            output = {
                k: answer[k]
                for k in (
                    "camera",
                    "status",
                    "stop",
                    "start",
                    "end",
                    "locations",
                    "word",
                    "unknown",
                    "text",
                    "probability",
                )
                if k in answer
            }
            report = dict(
                format="scan-review/1",
                reader=READER,
                estimator=self.stamp,
                source=sha256(source).hexdigest(),
                scores=scores,
                proposed=output,
                threshold=quality.THRESHOLD,
                qualifies=propose(scores, answer),
                scope=SCOPE,
                notice=CAN_READ,
                native_seconds=perf_counter() - started,
            )
            return export(directory, query, answer, report, source)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    q = parser.add_mutually_exclusive_group(required=True)
    q.add_argument("--question")
    q.add_argument("--question-eqg", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New folder for result.json, EQG and PNG files",
    )
    parser.add_argument(
        "--estimator", required=True, help="SHA-256 of the fitted predictor"
    )
    parser.add_argument(
        "--cuda", action="store_true", help="Use one reserved workstation GPU"
    )
    args = parser.parse_args(argv)
    if not args.image.is_file() or not 0 < args.image.stat().st_size <= 64 << 20:
        parser.error("Use an uncut page up to 64 MiB")
    if args.out.exists():
        parser.error("Choose a new output directory")
    os.umask(0o077)
    import torch

    torch.set_num_threads(1)
    source = args.image.read_bytes()
    query = args.question if args.question is not None else args.question_eqg

    def call(device):
        reader = Reader.load(args.estimator, device)
        return reader.read(source, query, args.out)

    peak = 0
    if args.cuda:
        from research.stream_runtime import job

        with job(0.75) as run:
            if run.world != 1:
                raise RuntimeError("One GPU required")
            r = call(run.device)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
    else:
        r = call("cpu")
    guess = r["proposed"]
    print(
        json.dumps(
            dict(
                result=str(args.out / "result.json"),
                marks=r["strips"].get("answer", {}).get("marks", 0),
                text=guess.get("text") if not guess.get("unknown") else None,
                confidence=r["scores"]["ink"],
                clears_threshold=r["qualifies"],
                notice=r["notice"],
                peak_gpu=peak,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
