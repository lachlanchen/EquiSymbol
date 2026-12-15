"""Quote from a visual stream or write freely. Preserve the original ink."""

from dataclasses import asdict
from hashlib import sha256
from tempfile import TemporaryDirectory
from pathlib import Path
import json

from radial.ilm.__main__ import parser
from radial.ilm.records import Media
from radial.stream_ink_sheet import unpack
from . import BookInput, DenseInput, ILM, Folio, TokenBridge


def run(o):
    if o.output.exists() or o.output.is_symlink():
        raise FileExistsError("Use a new output directory")
    reading = o.task == "read"
    if not o.question or (reading and not o.source):
        raise ValueError("Supply a question and, for read, its source")
    if bool(o.weights) != bool(o.sha256) or (o.weights and o.edition):
        raise ValueError("Choose a released edition or a local file with its SHA-256")
    if o.pictures_only and o.qwen_output:
        raise ValueError("Qwen conversion requires a text projection")
    if (not reading and (o.mode or o.edition or o.weights)) or (reading and o.maximum is not None):
        raise ValueError("Use edition, weights and mode for read, maximum for write")
    layer = (BookInput if o.camera == "book" else DenseInput)(press=o.press)
    net = (
        ILM.load(o.weights, o.sha256, layer=layer)
        if o.weights
        else ILM(layer=layer, edition=o.edition or "together")
    )
    partner = TokenBridge.qwen(o.qwen_tokenizer) if o.qwen_tokenizer else None
    if partner is None and (
        o.qwen_output or any(flag == "--qwen" for flag, _ in [*o.question, *(o.source or [])])
    ):
        raise ValueError("Supply --qwen-tokenizer with the Qwen3-VL tokenizer.json")
    decoder = Media(layer)

    def source(items):
        if any(flag == "--qwen" for flag, _ in items):

            def decode(flag, value):
                if flag == "--text":
                    return value
                if flag != "--qwen":
                    return decoder.file(flag.removeprefix("--"), value)
                with Path(value).open("rb") as f:
                    raw = f.read(262145)
                if len(raw) > min(decoder.remaining, 262144):
                    raise ValueError("Token ID file too large")
                decoder.remaining -= len(raw)
                ids = json.loads(raw)
                if not isinstance(ids, list):
                    raise ValueError("Expected a list of token IDs")
                return partner.pieces(ids)

            tape = layer.stream(*(decode(k, v) for k, v in items))
        else:
            tape = decoder.command(items)
        return tape.blind() if o.pictures_only else tape

    question = source(o.question)
    page = source(o.source) if o.source else None
    if reading:
        settings = dict(mode=o.mode or "aligned")
        answer = net.read(question, page, **settings)
        settings["edition"] = net.edition
    else:
        import torch

        torch.set_num_threads(1)
        settings = dict(maximum=128 if o.maximum is None else o.maximum, project=not o.pictures_only)
        answer = net.write(question, page, **settings)
    report = dict(
        task=o.task,
        settings=settings,
        press=o.press,
        camera=o.camera,
        question=question.fingerprint,
        source=page.fingerprint if page else None,
        stop=answer.stop,
        score=answer.score,
        cells=len(answer.visual),
        visual=answer.visual.fingerprint,
        origin=answer.origin,
        trace=answer.trace,
        corrections=answer.corrections,
    )
    files = {}
    if answer.copy is not None:
        report["address"] = asdict(answer.copy)
        files["address.bin"] = report["address"].pop("packet")
    if len(answer.visual):
        files["answer.html"] = answer.sheet()
        files["answer.png"] = answer.png()
        if (
            Folio.read(files["answer.png"]) != answer.visual
            or unpack(files["answer.html"]) != answer.visual
        ):
            raise ArithmeticError("Visual output did not survive serialization")
    if not o.pictures_only:
        p = answer.projection
        report["projection"] = dict(cells=p.cells, text=p.text, holes=p.holes, native_ids=p.tokens())
        if o.qwen_output:
            report["projection"]["qwen_ids"] = partner.project(p)
    report["files"] = {k: sha256(v).hexdigest() for k, v in files.items()}
    data = json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2)
    o.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=o.output.parent) as work:
        for k, v in files.items():
            (Path(work) / k).write_bytes(v)
        (Path(work) / "answer.json").write_text(data + "\n", encoding="utf8")
        Path(work).rename(o.output)
    return data


def main():
    p = parser()
    p.set_defaults(press="trained")
    p.add_argument("--qwen-tokenizer", type=Path, help="Optional local Qwen3-VL tokenizer.json")
    p.add_argument("--camera", choices=("book", "dense"), default="book")
    try:
        print(run(p.parse_args()))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
