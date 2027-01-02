"""Load one calibrated translation body on GPU 0 only when the task needs it."""

from contextlib import contextmanager
from pathlib import Path
import fcntl
import json
import os
import sys

from equisymbol.ink_translation.cli import parse


@contextmanager
def session(use_writer=True):
    import torch
    from research.vision_paths import gpu_lock
    from equisymbol.coherent_reading.reader import Reader
    from .desk import Desk, session as enter

    torch.set_num_threads(1)
    if not use_writer:
        with Reader() as eye:
            yield Desk(eye, None)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0") != "0":
        raise ValueError("Select GPU 0 for the calibrated writer")
    with gpu_lock().open("a+b") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("The project GPU is busy") from exc
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("The writer needs a CUDA device with bfloat16 support")
        free, total = torch.cuda.mem_get_info(0)
        if free < 14 << 30 or free < 0.85 * total:
            raise ValueError("The writer needs 14 GiB of free GPU memory")
        torch.cuda.set_per_process_memory_fraction(min(0.9, (16 << 30) / total), 0)
        torch.set_float32_matmul_precision("high")
        with enter() as desk:
            yield desk


def replace(spec):
    where, sep, name = spec.partition("=")
    if (
        not sep
        or not name
        or not where.isdecimal()
        or Path(name).stat().st_size > 16 << 20
    ):
        raise ValueError("Use a zero-based group number and a saved picture run")
    return int(where), Path(name).read_bytes(), None


def main(argv=None):
    page, q, opt = parse(argv)
    try:
        with session(page is None or opt.mode == "translate") as desk:
            if page is None:
                from .desk import serve

                serve(desk, opt.port, not opt.no_open)
                return 0
            answer = desk.submit(
                page,
                opt.mode,
                q,
                multiple=not opt.single,
                replace=replace(opt.replace) if opt.replace else None,
            )
            if opt.out:
                answer.save(opt.out)
            print(
                json.dumps(
                    dict(
                        text=answer.reply.text if answer.reply else "",
                        trace=answer.report,
                    ),
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
            return (
                0
                if answer.reply
                and answer.report.get("translation", {}).get("complete", True)
                else 3
            )
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
        print("EquiSymbol · " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
