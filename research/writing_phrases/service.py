"""Measure the table-free CPU program and retain all public use cases."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from statistics import median
import sys
import cv2
import torch
from equisymbol import write_phrase as app
from research.idiom_paths.service import REQUESTS
from research.surprising_ink import lines
from . import study as s, train, seal
from .study import c

EXAMPLES = s.A / "examples"
USE = "36c2513f2f23f71ee92c4c7d4a5c17d4bf9b9467f6a69f673d51b1c3be5cef81"


def signature(fit, meta):
    c.check(train.WEIGHTS, fit["weights"])
    key = app.checksum(app.read_state(train.WEIGHTS, False))
    return dict(
        retained=key,
        complete=fit["learned"],
        atlas=c.sha(app.read_gap.ROOT / "atlas.npz"),
        book=meta["files"]["book.npz"],
    )


def setting(book):
    reply = {}
    for flag in (False, True):
        tag = "comparison" if flag else "deployed"
        t = perf_counter()
        net = app.Reader.load(s.W, study=book, with_table=flag)
        elapsed = perf_counter() - t
        assert net.writer.inventory()["table"] > 0 if flag else net.writer.table is None
        tensors = net.writer.state_dict()
        cost = sum(x.nelement() * x.element_size() for x in tensors.values())
        cache = (
            sum(z.numel() * z.element_size() for eye in net.eyes for z in eye)
            + net.encoded.numel() * net.encoded.element_size()
        )
        reply[tag] = (
            net,
            dict(
                restore_s=elapsed,
                tensor_bytes=cost,
                parameters=net.writer.inventory(),
                encoded_bytes=cache,
            ),
        )
    return reply


def runtime(models, cases):
    for r, _ in models.values():
        _ = r.write(r.view("text", cases[0][0]))
    stats = {k: [] for k in models}
    for i in range(5):
        reference = None
        for tag in list(models)[:: 1 if i % 2 == 0 else -1]:
            reader = models[tag][0]
            t = perf_counter()
            outputs = [
                reader.write(reader.view("text", question)) for question, _ in cases
            ]
            batch = perf_counter() - t
            stats[tag].append(batch)
            if reference is not None:
                assert reference == outputs
            else:
                reference = outputs
    return {
        k: info
        | dict(pass_s=stats[k], median_s=median(stats[k]), requests=5 * len(cases))
        for k, (_, info) in models.items()
    }


def verify(dest, scan, reply, slot, n):
    a, strip, record = reply
    if n == 4:
        start = record["first"] - 1
        assert len(strip) == 4 and a.cells[start : start + 4] == strip.cells
    else:
        start = record["slot"] - 1
    assert (
        a.cells[:start] == scan.marks.cells[:start]
        and a.cells[start + n :] == scan.marks.cells[start + n :]
    )
    app.read_gap.publish(dest, scan, reply)
    for name, marks in (("source", scan.marks), ("answer", a), ("alternatives", strip)):
        assert lines.readback(dest, name) == marks
    return start + 1 == slot


def sample(model, cases, folder):
    report = []
    for j, (question, expected, bank) in enumerate(cases, 1):
        root = folder / f"{j:02}"
        views = lines.sources(root, dict(text=question))
        width = len(expected)
        assert width in (1, 4)
        slot = question.index("□") + 1
        assert question.count("□") == width
        row = dict(
            id=j, question=question, expected=expected, bank=bank, slot=slot, routes={}
        )
        report.append(row)
        for k, (kind, arg) in views.items():
            t = perf_counter()
            try:
                scan = model.view(kind, arg)
                if width == 4:
                    free = model.write(scan)
                    first = free[2]["first"]
                    decoded = free[2]["word"]
                else:
                    first = app.locate(scan, 1)
                    free = model.predict(scan, first)
                    decoded = (
                        None
                        if free[2]["no_drawing"]
                        else free[2]["options"][0]["reading"]
                    )
            except ValueError as exc:
                if kind != "image":
                    raise
                row["routes"][k] = dict(
                    right=False,
                    found=False,
                    offered=False if bank else None,
                    error=str(exc),
                    seconds=perf_counter() - t,
                )
                continue
            dt = perf_counter() - t
            target = root / k
            found = verify(target / "free", scan, free, slot, width)
            assert found == (first == slot)
            positioned = found and len(scan.marks) == len(question)
            right = positioned and decoded == expected
            details = dict(
                seconds=dt,
                error=None,
                found=positioned,
                first=first,
                right=right,
                word=decoded,
                size=len(scan.marks),
                raw=free[0].fingerprint,
                original=scan.marks.fingerprint,
            )
            if bank:
                # The ten-way comparison cannot change the preceding response.
                offered = model.write(
                    scan, options=[model.view("text", ch, scan.serif) for ch in bank]
                )
                assert offered[2]["free"] == free[2]
                assert verify(target / "offered", scan, offered, slot, 4) == found
                reply = bank[offered[2]["selected"] - 1]
                details.update(
                    offered=positioned and reply == expected,
                    chosen=reply,
                    contrast=reply != decoded,
                    unsupported=offered[2]["unsupported"],
                )
            if k == "text":
                anchor = free
            elif kind != "image":
                assert free == anchor
            row["routes"][k] = details
    return report


def main(pin):
    start = s.begin("service")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if EXAMPLES.exists():
        raise FileExistsError(EXAMPLES)
    check, b = s.load("recount", pin)
    report, h = s.load("result", check["result"])
    _, base, (_, bundle, fit, _) = seal.admit(report["seal"])
    meta, b0 = s.material(fit["material"])
    example = s.old.A / "requests.json"
    use = s.A / "use.md"
    c.check(use, USE)
    inputs = c.read(example, REQUESTS)
    b |= (
        h
        | base
        | b0
        | s.bind(
            s.D / "service.py",
            use,
            example,
            s.old.R / "service.py",
            s.old.prior.P / "lines.py",
            "equisymbol/read_gap.py",
            "equisymbol/read_phrase.py",
            "equisymbol/write_phrase.py",
            "equisymbol/visible_reply.py",
            "equisymbol/illustrated_release.py",
            "radial/ilm/tokens.py",
            s.M / "square_lines.py",
            s.M / "exchange.py",
        )
    )
    pinbook = signature(fit, meta)
    models = setting(pinbook)
    table = runtime(models, inputs["requests"])
    reader = models["deployed"][0]
    cases = [(question, j, inputs["bank"]) for question, j in inputs["requests"]]
    cases.extend(
        [
            (
                "做人要□□□□，说到做到。",
                "言而有信",
                ["言而有信", "纸上谈兵", "东张西望"],
            ),
            ("展览馆每周一闭□，节假日除外。", "馆", None),
        ]
    )
    files = {}
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp)
        reports = sample(reader, cases, root)
        known = set(bundle["names"].tolist())
        for a in reports:
            a["expected_in_training"] = (
                a["expected"] in known if len(a["expected"]) == 4 else None
            )
        metrics = {
            mode: {
                key: sum(bool(r["routes"][mode].get(key)) for r in reports[:10])
                for key in ("right", "found", "offered")
            }
            for mode in lines.METHODS
        }
        for original in sorted(root.rglob("*")):
            if not original.is_file():
                continue
            suffix = str(original.relative_to(root))
            path = EXAMPLES / suffix
            files[suffix] = c.install(
                path, lambda stream: stream.write(original.read_bytes())
            )
            path.chmod(0o644)
            for parent in path.parents:
                if parent == s.A:
                    break
                parent.chmod(0o755)
            c.check(path, files[suffix])
    s.finish(
        "service",
        start,
        b,
        model=pinbook,
        recount=pin,
        files=files,
        cases=reports,
        totals=metrics,
        timing=table,
    )
    print(metrics, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
