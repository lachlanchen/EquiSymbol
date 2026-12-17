"""Check the same public reading and editing operations on a single CPU model.

Use small, published examples solely to check that the model and the command
line preserve the displayed marks, provenance and alternate input channels.
No corpus or individual accuracy score is required.
"""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import sys

import torch
from equisymbol import field
from radial.ilm.tokens import vocabulary
from radial.stream_folio import Folio
from radial import stream_symbols as codes

SAMPLES = Path("evidence/stream-v1/one-model/examples")
CASES = [
    ("en", "Who has a red coat?", "The baker wore a red coat. The sailor wore a blue coat."),
    ("zh", "树在哪里？", "院子里有两棵树，水池旁边是草地。"),
]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def native(line):
    return json.dumps(vocabulary().encode(line))


def stable(obj):
    if isinstance(obj, list):
        return list(map(stable, obj))
    if isinstance(obj, dict):
        return {k: stable(v) for k, v in obj.items() if k not in {"open_seconds", "seconds"}}
    return obj


def verify(save, record, report):
    assert stable(json.loads((save / "result.json").read_bytes())) == stable(
        json.loads(json.dumps(record))
    )
    assert all(sha(save / k) == v for k, v in record["files"].items())

    def stream(stamp):
        return Folio.join((save / f).read_bytes() for f in stamp["frames"])

    def frames(stamp):
        if not stamp["count"]:
            return
        f = stream(stamp)
        assert f.fingerprint == stamp["fingerprint"] and len(f) == stamp["count"]
        report["streams"] += 1

    for k in record["page"]:
        frames(k["observed"])
        frames(k["working"])
    for item in record["answers"]:
        for k in ("source", "answer"):
            if k in item:
                frames(item[k])
        spelling = item.get("spelling", {})
        if spelling.get("field"):
            packet = codes.decode((save / spelling["field"]).read_bytes())
            assert tuple(spelling["tokens"]) == tuple(packet.ids)
            report["packets"] += 1
        elif spelling.get("holes"):
            assert spelling.get("tokens") is None
            report["unspelled"] += 1


def exercise(model, path, pin, root):
    report = dict(streams=0, packets=0, unspelled=0, calls=0)
    checks = {}
    samples = {}

    def call(key, action, *argv):
        output = root / key
        args = field.parser().parse_args(
            [action, "--manifest", str(path), "--sha256", pin, "--output", str(output), *map(str, argv)]
        )
        field.validate(args)
        got = field.execute(args, model)
        assert got["parameters"] == model.inventory()["parameters"]
        verify(output, got, report)
        checks[key] = sha256(
            json.dumps(stable(got), ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        report["calls"] += 1
        return got

    def data(key, r):
        samples[key] = dict(
            length=r["length"],
            camera=r["camera"],
            returned=[
                dict(
                    start=u.get("start"),
                    end=u.get("end"),
                    stop=u.get("stop"),
                    text=u.get("spelling", {}).get("text"),
                    missing=u.get("spelling", {}).get("holes"),
                    visual=u.get("answer", {}).get("fingerprint"),
                    evidence=u.get("source", {}).get("fingerprint"),
                )
                for u in r["answers"]
            ],
        )

    for lang, q, txt in CASES:
        opts = ("--source", txt, "--question", q)
        ref = call(lang, "read", *opts, "--codes")
        data(lang, ref)
        page = ref["page"][0]
        assert page["start"] == 0 and page["end"] == ref["length"]
        source = root / lang

        def signal(key, line):
            f = root / (lang + "-" + key + ".walsh")
            f.write_bytes(codes.encode(json.loads(native(line))))
            return str(f)

        source_frames = json.dumps([str(source / n) for n in page["working"]["frames"]])
        for suffix, arguments in [
            ("ids", ["--source-tokens", native(txt), "--question-tokens", native(q)]),
            ("balanced", ["--source-walsh", signal("text", txt), "--question-walsh", signal("ask", q)]),
            ("frames", ["--source-frames", source_frames, "--question", q]),
        ]:
            got = call(lang + "-" + suffix, "read", *arguments, "--codes")
            assert stable(got) == stable(ref), suffix
        hidden = call(lang + "-pictures", "read", *opts, "--pictures-only")
        assert "spelling" not in hidden["answers"][0]
        both = (hidden["answers"][0], ref["answers"][0])
        assert stable(both[0]) == stable({k: v for k, v in both[1].items() if k != "spelling"})
        pen = call(lang + "-free", "write", *opts, "--codes", "--maximum", 32)
        data(lang + "-free", pen)

    photo = SAMPLES / "print.png"
    mark = SAMPLES / "mark.png"
    asks = ("Who wore a coat?", "What color was the coat?")
    opts = ("--source-image", photo, "--question", asks[0], "--question", asks[1], "--codes")
    pic = call("picture", "read", *opts)
    data("picture", pic)
    assert len(pic["answers"]) == 2
    before = pic["page"][0]
    edit = call("mark", "read", *opts, "--edit", "0=@" + str(mark))
    after = edit["page"][0]
    assert before["observed"] == after["observed"]
    assert before["boxes"] == after["boxes"]
    assert before["working"] != after["working"]
    data("mark", edit)
    page = model.open(photo.read_bytes())
    user = field.view(("mark", str(mark)))
    altered = page.replace(0, user)
    assert altered.slice(0, 1).cells[0] == user
    assert altered.slice(0, 1, original=True).cells == page.slice(0, 1, original=True).cells
    for i, q in enumerate(asks):
        a = page.ask(q)
        b = altered.replace(0, None).ask(q)
        assert a == b
        if a["status"] == "ok":
            assert a["visual"].fingerprint == pic["answers"][i]["answer"]["fingerprint"]
    return dict(
        report=report, checks=checks, samples=samples, images={k.name: sha(k) for k in (photo, mark)}
    )


def main(manifest, pin, output):
    torch.set_num_threads(1)
    path = Path(manifest)
    if not __debug__ or not pin or sha(path) != pin:
        raise ValueError("Provide the external model digest")
    if Path(output).exists():
        raise ValueError("Keep the original report")
    t = perf_counter()
    spec = json.loads(path.read_bytes())
    if spec["format"] == "equisymbol.phrase.v1":
        from equisymbol.phrase_system import System
    elif spec["format"] == "one-field/1":
        from equisymbol.field_system import OneField as System
    else:
        raise ValueError("Use a visual phrase or document model")
    model = System.load(path, pin, device="cpu")
    elapsed = perf_counter() - t
    with TemporaryDirectory() as tmp:
        result = exercise(model, path, pin, Path(tmp))
    assert not torch.cuda.is_initialized()
    result.update(
        parameters=model.inventory()["parameters"],
        format=spec["format"],
        model=pin,
        code=sha(Path(__file__)),
        restore_seconds=elapsed,
        wall_seconds=perf_counter() - t,
    )
    report = Path(output)
    report.parent.mkdir(exist_ok=True, parents=True)
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print("transport", result["report"], sha(report), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
