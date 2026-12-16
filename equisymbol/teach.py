"""Update one visual pen on a private course of typed or illustrated corrections."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from radial.stream_written_log import original
from radial.stream_folio import Folio
from .continuation import History
from .lessons import Lesson, concatenate, quote_answer
from .stream import decode
from .tune import Workshop
from .writer import load


def _local(folder, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("Use a relative path inside the course folder")
    p = (folder / name).resolve(strict=True)
    if not p.is_relative_to(folder):
        raise ValueError("Files must stay inside the course folder")
    return p


def _item(value):
    if isinstance(value, str):
        return "text", value
    if isinstance(value, dict) and len(value) == 1:
        return next(iter(value.items()))
    raise ValueError("Use a string or a single keyed object per part")


def _parts(value):
    if isinstance(value, list):
        if not value:
            raise ValueError("Use an explicit empty string for a stop without ink")
        return value
    return [value]


def _input(pipe, folder, spec):
    def part(value):
        k, v = _item(value)
        if k == "text" and isinstance(v, str):
            return v
        if k == "tokens" and isinstance(v, list):
            return decode(k, json.dumps(v))
        if k in ("ink", "image", "mark"):
            return decode(k, _local(folder, v))
        raise ValueError("Unknown input. Use text, tokens, image, ink or mark.")

    return pipe.prepare(*(part(v) for v in _parts(spec))).working.visual.strip_labels()


def lesson(pipe, row, folder):
    """Construct one visible lesson from a JSON object. File inputs are relative."""
    root = Path(folder).resolve(strict=True)
    if not isinstance(row, dict) or not {"question", "answer"} <= row.keys() <= {
        "question",
        "source",
        "answer",
        "start",
    }:
        raise ValueError("Supply question, answer and optionally source and start")
    question = _input(pipe, root, row["question"])
    source = _input(pipe, root, row["source"]) if "source" in row else None

    def event(value):
        k, v = _item(value)
        if k == "text" and isinstance(v, str):
            return v
        if k in ("copy", "copy_question") and isinstance(v, list) and len(v) == 2:
            return quote_answer(source if k == "copy" else question, *v)
        if k == "history" and isinstance(v, str):
            return History.load(_local(root, v))
        if k == "mark":
            glyph = decode(k, _local(root, v)).anonymous()
            return History(Folio((glyph,)), (1,))
        raise ValueError("Unknown answer. Use text, history, mark, copy or copy_question.")

    target = concatenate(*(event(v) for v in _parts(row["answer"])))
    return Lesson.make(None, question, target, source=source, start=row.get("start", 0))


def _unique(entries):
    row = dict(entries)
    if len(row) != len(entries):
        raise ValueError("Duplicate JSON field in a correction")
    return row


def _course(pipe, path):
    with path.open("rb") as src:
        for n, data in enumerate(src, 1):
            if data.strip():
                try:
                    yield lesson(pipe, json.loads(data, object_pairs_hook=_unique), path.parent)
                except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"Invalid lesson on line {n}. {exc}") from exc


def _digest(h, example):
    h.update(
        json.dumps(
            [
                original(example.page),
                example.answer.visual.fingerprint,
                example.answer.events,
                example.start,
            ],
            separators=(",", ":"),
        ).encode()
    )
    h.update(b"\n")


def train(state, pipe, path, epochs, batch, destination):
    """Stream ordered batches and export once. Multiple passes require identical visible lessons."""
    if min(epochs, batch) < 1:
        raise ValueError("Both epochs and batch size must be positive")
    out = Path(destination)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    src = Path(path).resolve(strict=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    expected = None
    initial = state.updates
    with TemporaryDirectory(dir=out.parent, prefix=".teach-") as tmp:
        folder = Path(tmp)
        curve = folder / "updates.jsonl"
        with curve.open("w") as log:
            for epoch in range(epochs):
                ink = sha256(b"visual-course/1")
                n = 0
                todo = []
                for ex in _course(pipe, src):
                    _digest(ink, ex)
                    n += 1
                    todo.append(ex)
                    if len(todo) == batch:
                        print(json.dumps(state.step(todo), allow_nan=False), file=log)
                        todo = []
                if not n:
                    raise ValueError("No lessons in the input file")
                if todo:
                    print(json.dumps(state.step(todo), allow_nan=False), file=log)
                if expected is not None and ink.hexdigest() != expected:
                    raise ValueError("Visible lessons changed while training")
                expected = ink.hexdigest()
                log.flush()
        export = folder / "result"
        pin = state.save(export)
        manifest = json.loads((export / "manifest.json").read_bytes())

        result = dict(
            visible=expected,
            examples=n,
            epochs=epochs,
            batch=batch,
            previous=initial,
            updates=state.updates,
            actions=state.actions,
            options=state.options,
            manifest_sha256=pin,
            writer_sha256=manifest["files"]["writer.safetensors"],
        )
        curve.rename(export / "updates.jsonl")
        (export / "training.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        export.rename(out)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("data", type=Path, help="JSONL file of ordered visual corrections")
    p.add_argument("--weights", type=Path, required=True, help="Shared starting writer.safetensors")
    p.add_argument("--sha256", required=True, help="SHA-256 of the original starting writer")
    p.add_argument("--output", type=Path, required=True, help="new final checkpoint folder")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--resume", type=Path, help="continue from the end of an earlier course")
    p.add_argument("--manifest-sha256", help="the SHA-256 of its manifest.json")
    p.add_argument("--scope", choices=("actions", "decoder", "all"))
    p.add_argument(
        "--forecast", type=float, help="optional future prediction weight with decoder or all"
    )
    p.add_argument("--horizon", type=int)
    p.add_argument("--rate", type=float)
    p.add_argument("--seed", type=int)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if (args.resume is None) != (args.manifest_sha256 is None):
        p.error("Supply --resume and --manifest-sha256 together")
    opts = {
        k: getattr(args, k)
        for k in ("scope", "rate", "horizon", "forecast", "seed")
        if getattr(args, k) is not None
    }
    if args.resume is not None and opts:
        p.error("A resumed workshop uses the options of the previous one")
    if min(args.epochs, args.batch) < 1:
        p.error("Use positive batch size and epochs")
    pipe = load(args.weights, args.sha256, device=args.device)
    if args.resume is None:
        state = Workshop(pipe, **opts)
    else:
        state = Workshop.resume(pipe, args.resume, args.manifest_sha256)
    record = train(state, pipe, args.data, args.epochs, args.batch, args.output)
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
