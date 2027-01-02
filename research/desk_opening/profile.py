"""Instrument selected constructors in a single foreground process. No changes persist."""

from __future__ import annotations
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch
from tempfile import TemporaryDirectory
import json
import os
import sys

from research.visual_dialogue import common as c

HERE = c.BASE / "desk-opening"
R = Path("research/desk_opening")
J = c.BASE / "field-batches" / "run.json"
PLAN = "1d829c40fdefa1679393fac62ad83b264aa62862b703dffdcd349efea1d43b9d"


class Recorder:
    def __init__(self):
        self.records = []
        self.stack = []

    @contextmanager
    def call(self, name):
        i = len(self.records)
        record = dict(i=i, name=name, parent=self.stack[-1] if self.stack else None)
        self.stack.append(i)
        self.records.append(record)
        start, cpu = perf_counter(), process_time()
        try:
            yield
        finally:
            record.update(seconds=perf_counter() - start, cpu=process_time() - cpu)
            if self.stack.pop() != i:
                raise RuntimeError("Broken call relation")

    def wrap(self, stack, host, method, tag, desc=None):
        original = getattr(host, method)

        @wraps(original)
        def timed(*args, **kwargs):
            with self.call(tag if desc is None else tag + "." + desc(*args, **kwargs)):
                return original(*args, **kwargs)

        # Module-level functions and ordinary constructor calls only.
        stack.enter_context(patch.object(host, method, timed))

    def totals(self):
        children = [0.0] * len(self.records)
        for entry in self.records:
            if entry["parent"] is not None:
                children[entry["parent"]] += entry["seconds"]
        rows = [
            dict(d, self_s=d["seconds"] - x)
            for d, x in zip(self.records, children, strict=True)
        ]
        if not rows or min(r["self_s"] for r in rows) < -1e-7:
            raise ValueError("Empty or overlapping measurements")
        return rows


def install(obs, manager):
    from equisymbol.phrase_ink import restore, alphabet, model, runtime, write
    from equisymbol.ink_translation import reading
    from equisymbol.full_script import model as extra, alphabet as second
    from equisymbol.answer_runs import tape, decoder
    from equisymbol.coherent_reading import reader

    for name, target in (
        ("model", model.Reader),
        ("visual_english", reading.Input),
        ("alphabet", alphabet.Alphabet),
        ("tape", tape.Tape),
        ("writer", decoder.Writer),
        ("camera", reader.Reader),
        ("branches", write.Branches),
    ):
        obs.wrap(manager, target, "__init__", name)
    for name, host, attribute in [
        ("visual_table", runtime, "open_alphabet"),
        ("projection", restore, "assign"),
        ("restore", restore, "restore"),
        ("expand", second, "expand"),
        ("palette", second, "palette"),
        ("read_letters", second, "inventory"),
        ("new_paths", second, "extra"),
        ("additional", extra, "additional"),
    ]:
        obs.wrap(manager, host, attribute, name)
    obs.wrap(manager, restore, "check", "check", lambda path, *_: Path(path).name)


def main(pin):
    os.umask(0o077)
    t = c.start()
    assert len(os.sched_getaffinity(0)) == 1
    target = HERE / "profile.json"
    assert not target.exists() and int(c.cost(t)["memory.max"]) <= 14 << 30
    previous = c.read(J, pin)
    c.verify(previous["bindings"])
    batch = c.BASE / "studio-batch.jsonl"
    old = previous["result"]["items"][6]
    assert previous["result"]["ready"] and old["line"] == 7 and old["complete"]
    fields = json.loads(batch.read_bytes().splitlines()[6])
    assert old["mode"] == fields["mode"] == "answer"
    page, ask = [c.BASE / fields[k]["file"] for k in ("page", "question")]
    bound = c.pins(
        [
            R / "__init__.py",
            R / "profile.py",
            "tests/test_desk_opening.py",
            c.check(HERE / "protocol.md", PLAN),
            J,
            batch,
            page,
            ask,
            "research/visual_dialogue/common.py",
            "research/field_batches/launch.py",
            "equisymbol/phrase_ink/restore.py",
            "equisymbol/phrase_ink/runtime.py",
            "equisymbol/full_script/model.py",
            "equisymbol/full_script/alphabet.py",
            "equisymbol/field_studio/__main__.py",
            "tools/ready_studio/runtime.py",
        ]
    )
    timeline = Recorder()
    with ExitStack() as patching:
        with timeline.call("import"):
            from PIL import Image
            import torch
            from equisymbol.field_studio.__main__ import opened
            from equisymbol.glyph_studio import profile
            from research.field_batches.launch import check_record

            profile.enable()
            install(timeline, patching)
        with timeline.call("lifetime"):
            with opened() as app:
                with timeline.call("start"):
                    dt = app.ready.open(True)
                    torch.cuda.synchronize()
                assert dt > 0
                with timeline.call("question"):
                    with Image.open(page) as pic, Image.open(ask) as q:
                        result = app.submit(pic, "answer", q)
                        torch.cuda.synchronize()
                with timeline.call("check"):
                    with TemporaryDirectory() as tmp:
                        dest = Path(tmp) / "record"
                        result.save(dest)
                        same = {
                            a: check_record(dest / a)
                            for a in ("input", "question", "citation", "answer")
                        }
                    assert (
                        same == old["components"] and result.reply.text == old["text"]
                    )
                    assert (
                        result.report["writing"]["stop"] == old["stop"]
                        and result.report["loading_seconds"] == 0
                    )
                    assert app.ready.large
                    peak = torch.cuda.max_memory_allocated(0)
                    del result
        assert app.ready.closed and app.ready.app is None
    rows = timeline.totals()
    assert peak < 16 << 30 and sum(x["name"] == "restore" for x in rows) == 1
    c.verify(bound)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0" and cost["wall_s"] < 900
    note = dict(
        phase="profile",
        verified=True,
        bindings=bound,
        previous=pin,
        components=same,
        status=old["stop"],
        loading=dt,
        events=rows,
        peak=peak,
        cost=cost,
    )
    for x in sorted(rows, key=lambda x: -x["self_s"])[:18]:
        print(x["name"], round(x["self_s"], 3), round(x["seconds"], 3), flush=True)
    print("profile", c.save(target, note), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
