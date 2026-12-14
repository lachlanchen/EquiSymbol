"""Single-core reading from editable anonymous pictures, text or token bytes.

A saved .edge always addresses the unchanged source. Attach a string projection
only when its original typed input has the same boundaries and pixels. Use
radial.quote_glance for the optional optical page segmenter and chat tokenizers.
"""

from __future__ import annotations
import argparse
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import cv2

from .stream_glance_cpu import Reader, Library, PARAMETERS
from .stream_folio import Folio
from .stream_ink_sheet import sheet, unpack


def field(options, key, shape):
    frame = getattr(options, key + "_frame")
    html = getattr(options, key + "_sheet")
    data = getattr(options, key + "_bytes")
    if frame is not None:
        return Folio.read(frame.read_bytes()), None, None
    if html is not None:
        return unpack(html.read_bytes()), None, None
    stops = None
    if data is None:
        text = getattr(options, key)
    else:
        raw = json.loads(data.read_bytes())
        if (
            not isinstance(raw, list)
            or not 0 < len(raw) <= 16384
            or any(not isinstance(x, str) or not x for x in raw)
        ):
            raise ValueError("Expected an array of nonempty base64 token bytes")
        parts = [b64decode(x, validate=True) for x in raw]
        text = b"".join(parts).decode("utf-8", "strict")
        stops = []
        start = 0
        for x in parts:
            stops.append((start, start + len(x)))
            start += len(x)
    value = shape(text)
    return value.cells, value, stops


def project(selected, source, tokens):
    if source is None:
        return None
    value = source.recover(selected.start, selected.pictures)
    a, b = source.offsets[selected.start], source.offsets[selected.stop]
    start = len(source.text[:a].encode())
    end = start + len(value.encode())
    out = dict(text=value, scalars=[a, b], utf8=[start, end])
    if tokens is not None:
        out["tokens"] = [
            {"index": j, "bounds": [max(start, x) - x, min(end, y) - x]}
            for j, (x, y) in enumerate(tokens)
            if x < end and y > start
        ]
    return out


def run(opts):
    t = perf_counter()
    cv2.setNumThreads(1)
    if opts.output.exists() or opts.output.is_symlink():
        raise FileExistsError("Choose a new output directory")
    lib = Library(*opts.kernel) if opts.kernel else None
    net = Reader.load(opts.fit, root=opts.root, lib=lib)
    match = getattr(opts, "link", None)
    if match:
        from . import stream_print_link, stream_glance_cpu

        linker = stream_print_link.Link.load(match, root=opts.root)
    loaded = perf_counter()
    from .stream_shaping import Shaper

    shape = Shaper()
    q, _, _ = field(opts, "question", shape)
    passage, source, tokens = field(opts, "source", shape)
    ready = perf_counter()
    pairs = []
    if match:
        observation = net.observe(q, passage)
        state, correspondence = linker.apply(observation)
        chosen = stream_glance_cpu.decode(net.logits(state), passage)
        for query_type, source_type in correspondence.items():
            pairs.append(
                dict(
                    question_cells=[
                        i for i, k in enumerate(observation.index[: len(q)]) if k == query_type
                    ],
                    source_cells=[
                        i for i, k in enumerate(observation.index[len(q) :]) if k == source_type
                    ],
                )
            )
    else:
        chosen = net.select(q, passage)
    decision = perf_counter()
    raw = chosen.pictures
    pictures = {
        "answer.png": raw.framed(min(len(raw), 16)),
        "answer.html": sheet(raw),
        "answer.edge": chosen.coordinate,
    }
    assert Folio.read(pictures["answer.png"]) == unpack(pictures["answer.html"]) == raw
    assert raw == passage.take(range(chosen.start, chosen.stop)).strip_labels()
    report = dict(
        arm="shift",
        method="forced-extraction",
        release=opts.fit,
        backend="avx2-fma",
        kernel=net.library.digest,
        parameters=PARAMETERS + (stream_print_link.PARAMETERS if match else 0),
        link=match,
        new_correspondences=pairs,
        start=chosen.start,
        end=chosen.stop,
        probability=chosen.probability,
        runner_up=chosen.alternative,
        question=q.fingerprint,
        source=passage.fingerprint,
        answer=raw.fingerprint,
        stop="edge",
        projection=None if opts.pictures_only else project(chosen, source, tokens),
        files={k: sha256(v).hexdigest() for k, v in pictures.items()},
        torch_imported="torch" in sys.modules,
        seconds=dict(
            load=loaded - t,
            compile=net.library.compile_seconds,
            prepare=ready - loaded,
            select=decision - ready,
        ),
    )
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=opts.output.parent) as tmp:
        dest = Path(tmp) / "answer"
        dest.mkdir()
        for name, value in pictures.items():
            (dest / name).write_bytes(value)
        (dest / "answer.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        dest.rename(opts.output)
    return report


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument(
        "--link",
        metavar="SHA256",
        help="Optional cross-print matcher. Changes comparisons only. Retains all original pictures.",
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--kernel",
        nargs=2,
        metavar=("TRUSTED_LOCAL_SO", "SHA256"),
        help="Caller-installed native code. Omit to build directly from project source.",
    )
    for key in ("question", "source"):
        args = parser.add_mutually_exclusive_group(required=True)
        args.add_argument("--" + key)
        args.add_argument("--" + key + "-sheet", type=Path)
        args.add_argument("--" + key + "-frame", type=Path)
        args.add_argument("--" + key + "-bytes", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pictures-only", action="store_true")
    return parser, parser.parse_args(argv)


def main():
    parser, opts = arguments()
    try:
        print(json.dumps(run(opts), ensure_ascii=False, allow_nan=False))
    except (ValueError, OSError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
