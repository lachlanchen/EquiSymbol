"""Write one answer through the optional persistent GPU decoder.

For repeated interactive use, call visual_steps.recorded(writer) once in Python.
The command below includes a fresh model restore and a new recording.
"""

import json
from time import perf_counter

from . import write_tied as ordinary
from .visual_steps import recorded


def main(argv=None):
    cli = ordinary.parser()
    cli.description = __doc__
    cli.set_defaults(device="cuda")
    cli.add_argument(
        "--capacity", type=int, default=256, help="total history and continuation length in events"
    )
    args = cli.parse_args(argv)
    if not args.question or args.device != "cuda" or args.cache is not None:
        cli.error("Supply a request and use CUDA without a CPU optical table")
    if args.output.exists() or args.output.is_symlink():
        cli.error("Use a new output directory")
    if not 1 <= args.maximum <= args.capacity <= 2048:
        cli.error("Use a positive limit and capacity up to 2048")
    try:
        model = ordinary.restore(args)
        started = perf_counter()
        compiled = recorded(model, actions=args.capacity)
        seconds = perf_counter() - started
        report = ordinary.run(compiled, args)
    except (ValueError, TypeError, OSError) as e:
        cli.error(str(e))
    print(
        json.dumps(
            dict(
                stop=report["stop"],
                count=report["answer"]["count"],
                ink=report["answer"].get("ink"),
                text=report.get("spelling", {}).get("text"),
                directory=str(args.output),
                record_seconds=seconds,
                respond_seconds=report["seconds"],
                events=compiled.writer.writer.counts(),
            ),
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
