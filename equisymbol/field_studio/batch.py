"""Serial local page work. Earlier replies are reopened from their paired pixels."""

from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys


MAX_LINE = 512 * 1024
MAX_ROWS = 500


class Invalid(ValueError):
    """A message safe to print without disclosing the input."""


def unique(fields):
    out = dict(fields)
    if len(out) != len(fields):
        raise Invalid("Duplicate key")
    return out


def lines(reader):
    """Every line has a permanent one-based address, even a rejected one."""
    number = 0
    while raw := reader.readline(MAX_LINE + 1):
        number += 1
        if number > MAX_ROWS:
            raise Invalid("Limit of 500 requests exceeded")
        if len(raw) > MAX_LINE:
            while raw and not raw.endswith(b"\n"):
                raw = reader.readline(MAX_LINE + 1)
            yield number, None
        else:
            yield number, raw


def compose(segments, folder, replies):
    """Take half-open glyph ranges in order, keeping both sets of pixels."""
    from equisymbol.paired_stream import PairedStrip
    from radial.stream_folio import Folio

    if not isinstance(segments, list) or not 1 <= len(segments) <= 32:
        raise Invalid("Use between 1 and 32 paired glyph ranges")
    original = []
    reading = []
    remaining = 32_000_000
    for part in segments:
        if not isinstance(part, dict) or set(part) not in (
            {"reply", "take"},
            {"file", "take"},
        ):
            raise Invalid("Each part requires take and one paired file or reply")
        bounds = part["take"]
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not all(isinstance(k, int) and not isinstance(k, bool) for k in bounds)
        ):
            raise Invalid("Expected two integer glyph positions")
        lo, hi = bounds
        if not 0 <= lo < hi <= 4096 or len(original) + hi - lo > 4096:
            raise Invalid("Use at most 4096 marks and valid intervals")
        source = field({k: v for k, v in part.items() if k != "take"}, folder, replies)
        if isinstance(source, Path):
            if source.suffix.lower() != ".eqr":
                raise Invalid("Compose only from paired .eqr files or earlier replies")
            source = source.read_bytes()
        piece = PairedStrip.loads(source).select(lo, hi)
        for out, layer in ((original, piece.original), (reading, piece.reading)):
            remaining -= sum(c.width * c.height for c in layer.cells)
            if remaining < 0:
                raise Invalid("Reduce the pixel count of the joined strips")
            out.extend(layer.cells)
    combo = PairedStrip(Folio(tuple(original)), Folio(tuple(reading)))
    saved = combo.eqr
    if PairedStrip.loads(saved) != combo:
        raise RuntimeError("Loss of ink during assembly")
    return saved


def field(item, folder, replies):
    if isinstance(item, str):
        if 0 < len(item) <= 81920:
            item.encode("utf-8")
            return item
    elif isinstance(item, dict) and len(item) == 1:
        key, value = next(iter(item.items()))
        if key == "parts":
            return compose(value, folder, replies)
        if key == "tokens" and isinstance(value, list):
            if 0 < len(value) <= 16384 and all(
                isinstance(k, int) and not isinstance(k, bool) and 0 <= k < 2**24
                for k in value
            ):
                return value
        if key == "file" and isinstance(value, str):
            part = Path(value)
            if part.is_absolute() or ".." in part.parts:
                raise Invalid("Use a relative file below the manifest folder")
            path = (folder / part).resolve(strict=True)
            if (
                not path.is_relative_to(folder)
                or not path.is_file()
                or not 0 < path.stat().st_size <= 16 << 20
            ):
                raise Invalid("Expected a nonempty local input file up to 16 MiB")
            return path
        if key == "reply" and isinstance(value, int) and not isinstance(value, bool):
            if value not in replies:
                raise Invalid("No completed earlier stream at that line")
            path, digest = replies[value]
            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_size > 16 << 20
            ):
                raise Invalid("Previous stream unavailable")
            data = path.read_bytes()
            if sha256(data).hexdigest() != digest:
                raise Invalid("Previous stream changed")
            return data
    raise Invalid("Expected text, a file, token IDs, paired ranges or an earlier reply")


def request(raw, folder, replies, features):
    if raw is None:
        raise Invalid("Line exceeds 512 KiB")
    try:
        row = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (json.JSONDecodeError, UnicodeError, RecursionError):
        raise Invalid("Expected one UTF-8 JSON object per line") from None
    known = {"mode", "page", "layout", "question", "temporary", "ordinal"}
    if (
        not isinstance(row, dict)
        or set(row) - known
        or not {"mode", "page"} <= row.keys()
    ):
        raise Invalid("Specify mode and page. Check for unknown keys")
    mode = row["mode"]
    layout = row.get("layout", "rows")
    temporary = row.get("temporary", False)
    index = row.get("ordinal", 0)
    if not isinstance(mode, str) or not isinstance(layout, str):
        raise Invalid("Use text for mode and layout")
    if mode not in ("read", "answer", "quick", "number", "work", "translate") and not (
        mode in ("recall", "paths") and features.accepts(mode)
    ):
        raise Invalid("Task unavailable")
    if (mode in ("quick", "answer")) != ("question" in row):
        raise Invalid("Only quick and answer need a question")
    if (
        not isinstance(index, int)
        or isinstance(index, bool)
        or not 0 <= index < 2**32
        or ("ordinal" in row and mode != "paths")
    ):
        raise Invalid("Only paths accepts an unsigned 32-bit ordinal")
    if not isinstance(temporary, bool) or (
        temporary
        and (mode != "answer" or layout in ("arthan", "artlatin", "paragraph"))
    ):
        raise Invalid("Temporary marks require a page answer")
    if layout not in ("rows", "columns"):
        if mode not in ("read", "answer") or not (
            layout in ("strokes", "letters", "spaces", "arthan", "artlatin")
            or (layout == "paragraph" and features.mixed)
        ):
            raise Invalid("Layout unavailable for this task")
    if mode == "quick":
        mode = "answer"
        layout = "quick-" + layout
    page = field(row["page"], folder, replies)
    q = field(row["question"], folder, replies) if "question" in row else None
    return (
        row["mode"],
        (page, mode, q),
        dict(layout=layout, temporary=temporary, ordinal=index),
    )


def item(result, mode, index, home, replies):
    """Never retype the reply. Publish a reference only after a disk readback."""
    folder = home / f"{index:04d}"
    result.save(folder)
    reply = result.reply
    meta = result.report
    status = meta.get("status")
    stop = (meta.get("writing") or {}).get("stop")
    complete = (
        reply is not None
        and status not in ("limit", "empty", "declined")
        and stop != "limit"
        and ((meta.get("translation") or {}).get("complete") is not False)
    )
    out = dict(
        line=index,
        mode=mode,
        folder=folder.name,
        status=status,
        stop=stop,
        complete=complete,
        text=reply.text if reply else "",
        accepted=meta.get("accepted"),
        path=meta.get("path"),
        loaded=meta.get("writer_loaded"),
        loading_seconds=meta.get("loading_seconds"),
        seconds=meta.get("total_with_load"),
    )
    if reply is not None:
        path = (
            folder / ("input" if reply is result.source else "answer") / "reading.eqr"
        )
        if path.read_bytes() != reply.eqr:
            raise RuntimeError("Inconsistent saved stream")
        digest = sha256(reply.eqr).hexdigest()
        out.update(stream=path.relative_to(home).as_posix(), sha256=digest)
        if complete:
            replies[index] = (path, digest)
    return out


def run(stream, base, target, engine, features, send):
    """Continue on malformed lines. Stop on I/O or device failure."""
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    earlier = {}
    count = 0
    code = 0
    for count, raw in lines(stream):
        try:
            mode, args, kwargs = request(raw, base, earlier, features)
            result = engine.submit(*args, **kwargs)
        except Invalid as exc:
            send(dict(line=count, complete=False, error=str(exc)))
            code = 2
            continue
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            OSError,
            OverflowError,
            RecursionError,
        ):
            send(
                dict(
                    line=count,
                    complete=False,
                    error="Check the input and availability of the chosen model",
                )
            )
            code = 2
            continue
        record = item(result, mode, count, target, earlier)
        send(record)
        if not record["complete"] and code == 0:
            code = 3
    if not count:
        raise Invalid("No requests supplied")
    return code


def main(argv, features, factory, opened):
    from equisymbol.glyph_studio.__main__ import workspace

    parser = argparse.ArgumentParser(
        description="Read a local JSONL request list in one session.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--batch",
        required=True,
        metavar="JOBS.jsonl",
        help="One job per line. Use - for stdin.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        metavar="NEW_DIR",
        help="Create a new private output folder.",
    )
    opts = parser.parse_args(argv)
    opts.drawing = None

    output = sys.stdout

    def show(row):
        print(
            json.dumps(row, ensure_ascii=False, allow_nan=False),
            file=output,
            flush=True,
        )

    try:
        if opts.batch == "-":
            base = Path.cwd().resolve()
            handle = nullcontext(sys.stdin.buffer)
        else:
            manifest = Path(opts.batch).resolve(strict=True)
            if not manifest.is_file():
                raise Invalid("Use a JSONL file or standard input")
            handle = manifest.open("rb")
            base = manifest.parent
        with handle as stream, redirect_stdout(sys.stderr), workspace(
            None, None, opts
        ), opened(features, factory) as engine:
            return run(stream, base, opts.out, engine, features, show)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print("Studio · " + str(exc), file=sys.stderr)
        return 2
