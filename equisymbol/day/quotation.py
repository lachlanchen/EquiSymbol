"""A personal, explicitly selected quotation model in the offline reading desk."""

from argparse import ArgumentParser
import asyncio
from base64 import b64decode
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from aiohttp import web

from . import questions, visual, workbook as w
from .desk import check

KEY = "quotation"
HOME = Path(__file__).resolve().parents[2]
CURRENT = Path(os.environ.get("ILM_CALLER_DIRECTORY") or os.getcwd())


def digest(data):
    return sha256(data).hexdigest()


def path(name):
    return CURRENT / Path(name).expanduser()


def assign(net, page, question, cancel=None):
    result, view, capture = net.ask(page, question)
    check(cancel)
    record = w.Record()
    changed = record.capture(view, len(view.question))
    if capture is not None:
        record.add("capture", capture.stream(0, len(capture)), field=capture)
    source = record.add("original", result.source.ink)
    answer = record.add("answer", result.answer.ink)
    if (source["packet"], answer["packet"]) != (
        digest(result.source.payload),
        digest(result.answer.payload),
    ):
        raise ArithmeticError("A selected strip changed during delivery")
    where = record.span(
        view, result.start, result.stop, "quote", source=result.source.ink
    )
    return dict(
        action="quote",
        changed=changed,
        used_previous=False,
        offered_previous=False,
        windows=len(view.windows),
        locations=[where],
        mass=result.probability,
        strips=record.strips,
        blobs=record.blobs,
    )


class Desk(questions.Desk):
    """One active reader at a time. The course never changes the standard readers."""

    def __init__(self, folder, pin):
        super().__init__()
        self.folder = folder
        self.pin = pin

    def about(self):
        d = super().about()
        lens = d["lens"]
        choice = dict(
            title="My course · Find a quotation",
            title_zh="我的训练 · 摘录原文",
            can_decline=False,
            previous=False,
            pin=self.pin,
            research=True,
            purpose="Supply a passage and a question it answers. Your course always selects a passage, even if the answer is absent. Check the highlighted words.",
            purpose_zh="请提供包含答案的段落和问题。此模型总会摘录一段，即使原文没有答案。请核对高亮内容。",
        )
        lens["readers"] = {KEY: choice, **lens["readers"]}
        lens["default"] = KEY
        return d

    def load(self, key):
        if key != KEY:
            return super().load(key)
        if self.key == KEY and self.engine is not None:
            return False
        from ..quote_fit import Reader

        self.key = self.engine = None
        gc.collect()
        self.engine = Reader.load(self.folder, self.pin)
        self.key = KEY
        return True

    def answer(self, row, pulse=None, cancel=None):
        if (
            not isinstance(row, dict)
            or row.get("mode") != "lens"
            or row.get("reader") != KEY
        ):
            return super().answer(row, pulse, cancel)
        with self.lock:
            start = perf_counter()
            check(cancel)
            (fmt, page), (channel, q), _ = w.inputs(dict(row, reader="unified"))
            if pulse and self.key != KEY:
                pulse("restore")
            before = perf_counter()
            cold = self.load(KEY)
            ready = perf_counter()
            check(cancel)
            if pulse:
                pulse("read")
            result = assign(self.engine, page, q, cancel)
            end = perf_counter()
            return dict(
                native=True,
                reader=KEY,
                release=self.pin,
                input=fmt,
                question_input=channel,
                restore_s=ready - before if cold else 0.0,
                warm_s=end - ready,
                seconds=end - start,
                **result,
            )


async def serve(desk, port, show):
    app = questions.application(desk, port)
    runner = web.AppRunner(
        app, access_log=None, auto_decompress=False, shutdown_timeout=15
    )
    await runner.setup()
    try:
        await web.TCPSite(runner, visual.HOST, port).start()
        print("Local quotations · Press Ctrl+C to close.", flush=True)
        visual.boot.show(port, show)
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def output(name):
    out = path(name).absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError("Use an unused destination for your results.")
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    return out


def learn(args):
    import torch
    from .. import quote_fit as f, quote_lessons as l

    out = output(args.out)
    if not 1 <= args.passes <= 100:
        raise ValueError("Choose 1 to 100 passes.")
    cuda = args.device == "cuda"
    if cuda:
        if not torch.cuda.is_available():
            raise ValueError("Choose CPU or check the CUDA installation.")
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
    start = perf_counter()
    parent = l.parent()
    with TemporaryDirectory(dir=out.parent) as tmp:
        source = path(args.lessons)
        if not source.is_file():
            raise ValueError("Use a JSONL lesson file.")
        sample = Path(tmp) / "course.safetensors"
        index = l.encode(parent, source, sample)
        data = l.load(sample, index["assets"])
        print("Lessons", len(data[0]), "Visual windows", index["windows"], flush=True)
        root = Path(tmp) / "run"
        report, pin = f.fit(parent, data, root, passes=args.passes, device=args.device)
        test = f.restore(parent, root, pin)
        assert not test.training
        receipt = dict(
            lessons=index,
            model=pin,
            seconds=perf_counter() - start,
            device=torch.cuda.get_device_name() if cuda else "CPU",
        )
        write(root / "course.json", receipt)
        root.rename(out)
    print(
        "Saved",
        out,
        "\nModel SHA-256",
        pin,
        "\nUpdated entries",
        report["setup"]["trainable"],
    )


def write(file, obj):
    file.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def export(result, out):
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "capture"
        root.mkdir(mode=0o700)
        blobs = result["blobs"]
        for key, item in result["strips"].items():
            if not key.isalnum():
                raise ValueError("Unknown strip")
            for attr, ext in [
                ("packet", ".eqg"),
                ("png", ".png"),
                ("framed", "-ruler.png"),
            ]:
                if attr in item:
                    ident = item[attr]
                    data = b64decode(blobs[ident], validate=True)
                    if digest(data) != ident:
                        raise ValueError("File integrity error")
                    (root / (key + ext)).write_bytes(data)
        write(root / "reading.json", {k: v for k, v in result.items() if k != "blobs"})
        root.rename(out)


def prompt(text, file):
    if text is not None:
        return dict(kind="text", data=text)
    item = path(file)
    if not item.is_file() or not 0 < item.stat().st_size <= 32000000:
        raise ValueError("Select a file smaller than 32 MB.")
    if item.suffix.lower() in (".txt", ".json"):
        return dict(
            kind="ids" if item.suffix.lower() == ".json" else "text",
            data=item.read_text("utf-8"),
        )
    return dict(kind="pixels", data=w.encode(item.read_bytes()))


def given(folder, pin=None):
    file = folder / "fit.json"
    if not file.is_file() or file.stat().st_size > 128000:
        raise ValueError("Choose a training folder containing fit.json.")
    check_sum = digest(file.read_bytes())
    if pin is None:
        receipt = folder / "course.json"
        if not receipt.is_file() or receipt.stat().st_size > 1024**2:
            raise ValueError("Give the SHA-256 of fit.json using --pin.")
        pin = json.loads(receipt.read_bytes()).get("model")
    if check_sum != pin:
        raise ValueError("The recorded course digest differs from fit.json.")
    return Desk(folder, pin)


def main():
    p = ArgumentParser(
        allow_abbrev=False,
        description="Teach the local reader to quote the original marks on your pages.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    train = sub.add_parser(
        "train",
        allow_abbrev=False,
        help="Fit a rank-eight update from a private JSONL lesson file.",
    )
    train.add_argument("lessons")
    train.add_argument("--out", required=True)
    train.add_argument("--passes", type=int, default=3)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for cmd, title in [
        ("ask", "Answer and save EQG and PNG strips."),
        ("open", "Open the course locally."),
        ("check", "Verify and load the trained course."),
    ]:
        part = sub.add_parser(cmd, allow_abbrev=False, help=title)
        part.add_argument("folder")
        part.add_argument(
            "--pin", help="Trusted SHA-256 of fit.json. Otherwise use course.json."
        )
        if cmd == "open":
            part.add_argument("--port", type=int, default=visual.PORT)
            part.add_argument("--no-browser", action="store_true")
        elif cmd == "ask":
            for k in ["page", "question"]:
                opts = part.add_mutually_exclusive_group(required=True)
                opts.add_argument("--" + k, help="Typed " + k)
                opts.add_argument(
                    "--" + k + "-file",
                    help="Image, EQG packet, plain .txt or native ID list in .json",
                )
            part.add_argument("--out", required=True)
    args = p.parse_args()
    os.umask(0o077)
    import torch

    torch.set_num_threads(1)
    try:
        if args.command == "train":
            learn(args)
            return 0
        desk = given(path(args.folder), args.pin)
        if args.command == "open":
            if not 1024 <= args.port <= 65535:
                p.error("Use a local port between 1024 and 65535.")
            asyncio.run(serve(desk, args.port, not args.no_browser))
        elif args.command == "check":
            desk.load(KEY)
            print("Restored", desk.pin)
        else:
            out = output(args.out)
            data = desk.answer(
                dict(
                    mode="lens",
                    reader=KEY,
                    page=prompt(args.page, args.page_file),
                    question=prompt(args.question, args.question_file),
                    previous=None,
                )
            )
            export(data, out)
            print(
                "Quotation",
                out / "answer.png",
                "\nOriginal marks",
                out / "original.eqg",
            )
        return 0
    except KeyboardInterrupt:
        return 130
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        ArithmeticError,
        w.BadInput,
    ) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
