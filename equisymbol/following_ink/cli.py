"""The evaluated foreground desk. Read and quote without loading the translator."""

from contextlib import contextmanager, nullcontext
import fcntl
import json
import os
from pathlib import Path
import sys

from equisymbol.ink_translation.cli import parse, intervention


@contextmanager
def device(requested):
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError("Choose auto, cpu or cuda for EQUISYMBOL_WRITER_DEVICE")
    if requested == "cpu" or os.getenv("CUDA_VISIBLE_DEVICES") in ("-1", ""):
        if requested == "cuda":
            raise ValueError("No GPU selected")
        yield "cpu"
        return
    import torch
    from research.vision_paths import gpu_lock

    available = False
    with gpu_lock().open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info(0)
                available = free > 5 << 30 and free >= 0.85 * total
        except (BlockingIOError, RuntimeError):
            pass
        if available:
            torch.cuda.set_per_process_memory_fraction(min(0.8, (5 << 30) / total), 0)
            torch.set_float32_matmul_precision("highest")
            yield "cuda"
            return
    if requested == "cuda":
        raise ValueError("GPU 0 is unavailable or in use")
    yield "cpu"


@contextmanager
def session(index=None, *, use_writer=True, requested="auto", trial=False):
    from .runtime import Engine, DEFAULT
    from .desk import Desk

    index = Path(index or DEFAULT)
    meta = json.loads(index.read_bytes())
    if not meta["verified"] or not trial and not meta["eligible"]:
        raise ValueError("No supported draft release installed")
    if meta["reader"] == "coherent":
        from equisymbol.coherent_reading.reader import Reader
    elif meta["reader"] == "original":
        from tools.read_glyphs import Reader
    else:
        raise ValueError("Unknown camera")
    with device(requested) if use_writer else nullcontext("cpu") as target:
        with Reader() as scanner:
            if (getattr(scanner, "patch", None) or scanner.model) != meta["camera"]:
                raise ValueError("The camera differs from the selected release")
            engine = (
                Engine.load(index=index, device=target, trial=trial)
                if use_writer
                else None
            )
            yield Desk(scanner, engine)


def main(argv=None):
    page, q, opt = parse(argv)
    try:
        import torch
        from .desk import serve

        torch.set_num_threads(1)
        with session(
            use_writer=page is None or opt.mode == "translate",
            requested=os.getenv("EQUISYMBOL_WRITER_DEVICE", "auto"),
        ) as studio:
            if page is None:
                serve(studio, opt.port, not opt.no_open)
                return 0
            edit, seen = (
                intervention(opt.replace) if opt.replace is not None else (None, None)
            )
            result = studio.submit(
                page, opt.mode, q, multiple=not opt.single, replace=edit
            )
            if seen is not None:
                if not seen:
                    raise ValueError("No glyph at that position before stop")
                result.report["intervened_at"] = seen[0]
            if opt.out:
                result.save(opt.out)
            print(
                json.dumps(
                    dict(
                        text=result.reply.text if result.reply else "",
                        trace=result.report,
                    ),
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
            if not result.reply or not result.report.get("translation", {}).get(
                "complete", True
            ):
                return 3
            return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
        print("EquiSymbol · " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
