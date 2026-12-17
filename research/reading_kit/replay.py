"""Run a detached installation against the published transport checks.

Invoke python -m research.reading_kit.replay READER INVENTORY_SHA REPORT.
The isolated interpreter receives the transport exercise but no expected answers.
Only the outer process opens the published record, after both test processes exit.
"""

from __future__ import annotations
from base64 import b64encode, b64decode
from hashlib import sha256
from pathlib import Path
import json
import os
import resource
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from urllib.request import build_opener, ProxyHandler, Request


ORIGINAL = Path("evidence/stream-v1/visual-phrases/transport.json")
ORIGINAL_HASH = "ad8c23036e08dedb321846428f933e2d0956d11bda5600624406cadbc76b1784"
EXERCISE = Path("research/glyph_transport.py")
ASKS = ("Who wore a coat?", "What color was the coat?")


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def probe(room, root, expected):
    from equisymbol.lightbox import Local, MIME
    from radial.stream_folio import Folio

    web = build_opener(ProxyHandler({}))
    raw = (root / "examples" / "print.png").read_bytes()
    with Local(room, 0, examples=root / "examples") as service:
        url = service.url

        def post(op, **kwargs):
            obj = json.dumps(dict(op=op, **kwargs)).encode()
            req = Request(
                url + "/page", obj, headers={"Content-Type": "application/json", "Origin": url}
            )
            with web.open(req, timeout=20) as r:
                return json.load(r)

        worker = Thread(target=service.serve_forever, daemon=True)
        worker.start()
        try:
            for endpoint, (file, mime) in MIME.items():
                with web.open(url + endpoint, timeout=10) as r:
                    assert r.read() == (root / "equisymbol" / "lightbox_ui" / file).read_bytes()
                    assert r.headers["Content-Type"] == mime
            assert post("model")["digest"] == room.info["digest"]
            opened = post("open", source={"image": b64encode(raw).decode()})
            assert opened["length"] == expected["length"] and opened["camera"] == expected["camera"]
            count = 0
            for question, ref in zip(ASKS, expected["returned"], strict=True):
                response = post("read", revision=opened["revision"], question={"text": question})
                actual = response["reply"]
                for key in ("start", "end", "stop"):
                    assert actual.get(key) == ref[key]
                assert actual.get("spelling", {}).get("text") == ref["text"]
                for label, key in (("answer", "visual"), ("source", "evidence")):
                    if label not in actual:
                        assert ref[key] is None
                        continue
                    frames = []
                    for f in actual[label]["frames"]:
                        piece = response["files"][f]
                        data = b64decode(piece["data"], validate=True)
                        assert sha256(data).hexdigest() == piece["sha256"]
                        frames.append(data)
                    assert Folio.join(frames).fingerprint == ref[key]
                    count += 1
            assert post("close", revision=opened["revision"]) == {"closed": True}
        finally:
            service.shutdown()
            worker.join(timeout=10)
            assert not worker.is_alive()
    return count


def detached(kit, pin, checkout):
    start = perf_counter()
    outside = Path.cwd()
    assert not outside.is_relative_to(checkout)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(kit))

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.path.abspath(os.fsdecode(args[0])))
            if path.is_relative_to(checkout) and not path.is_relative_to(kit):
                raise RuntimeError(
                    "Unexpected read from training checkout: " + str(path.relative_to(checkout))
                )
        if event == "socket.connect" and args[1][0] != "127.0.0.1":
            raise RuntimeError("Expected a local connection")

    sys.addaudithook(audit)
    runner = runpy.run_path(str(kit / "__main__.py"))
    cfg, proof = runner["verify"](kit, pin)
    os.chdir(kit)
    room = runner["reader"](kit, cfg, "cpu")
    loaded = perf_counter() - start
    import glyph_transport as compare
    import torch

    assert not torch.cuda.is_initialized()
    compare.SAMPLES = kit / "examples"
    cases = compare.exercise(room.model, kit / cfg["model"], room.info["digest"], outside)
    count = probe(room, kit, cases["samples"]["picture"])
    used = []
    for name, mod in tuple(sys.modules.items()):
        if name.partition(".")[0] in ("equisymbol", "radial"):
            rel = Path(mod.__file__).resolve().relative_to(kit).as_posix()
            assert rel in cfg["members"]
            used.append(rel)
    assert used and not torch.cuda.is_initialized()
    kind = resource.getrusage(resource.RUSAGE_SELF)
    from importlib.metadata import version

    result = dict(
        cases=cases,
        setup_seconds=loaded,
        elapsed_seconds=perf_counter() - start,
        inventory=proof,
        application_modules=len(set(used)),
        loopback_streams=count,
        rss_kib=kind.ru_maxrss,
        python=sys.version.split()[0],
        packages={p: version(p) for p in ("torch", "Pillow", "numpy", "safetensors", "tokenizers")},
    )
    (outside / "detached.json").write_text(json.dumps(result, ensure_ascii=False))


def main(install, expected, dest):
    from . import start, export

    assert __debug__
    root = Path(install).resolve(strict=True)
    cfg, digest = start.verify(root, expected)
    target = Path(dest)
    if target.exists():
        raise FileExistsError(target)
    # Repeat the export on the same device, reusing the weights without rewriting them.
    with TemporaryDirectory(dir=root.parent) as tmp:
        package = export.export(Path(tmp) / "reader", cfg["model"], cfg["weights_sha256"])
        assert digest == package["sha256"]
    env = os.environ.copy()
    for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONDONTWRITEBYTECODE"):
        env.pop(k, None)
    for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

    def invoke(cwd, *args):
        t = perf_counter()
        p = subprocess.run(
            [sys.executable, *map(str, args)],
            cwd=cwd,
            env=env,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            timeout=100,
        )
        return p.stdout, perf_counter() - t

    with TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        assert not any(cwd.iterdir())
        env["XDG_CACHE_HOME"] = str(cwd / "cache")
        status, _ = invoke(cwd, root, "check", digest)
        assert json.loads(status)["sha256"] == digest
        (cwd / "text.png").write_bytes((root / "examples" / "print.png").read_bytes())
        out, elapsed = invoke(
            cwd,
            root,
            "read",
            "--source-image",
            "text.png",
            "--question",
            ASKS[0],
            "--question",
            ASKS[1],
            "--codes",
            "--output",
            "answer",
        )
        record = json.loads((cwd / "answer" / "result.json").read_text())
        assert json.loads(out)["model"] == cfg["weights_sha256"] == record["model"]
        assert all(hashfile(cwd / "answer" / file) == h for file, h in record["files"].items())
        (cwd / "glyph_transport.py").write_bytes(EXERCISE.read_bytes())
        (cwd / "probe.py").write_bytes(Path(__file__).read_bytes())
        invoke(cwd, "-B", "probe.py", "--detached", root, digest, export.ROOT)
        check = json.loads((cwd / "detached.json").read_bytes())
        assert (cwd / "picture" / "result.json").exists()
        command_files = json.loads((cwd / "picture" / "result.json").read_text())["files"]
        assert command_files == record["files"]
    assert hashfile(ORIGINAL) == ORIGINAL_HASH
    orig = json.loads(ORIGINAL.read_bytes())
    cases = check.pop("cases")
    for k, v in cases.items():
        assert v == orig[k], k
    assert cfg["weights_sha256"] == orig["model"]
    assert start.verify(root, expected)[1] == digest
    check.update(
        package=package,
        sample=orig["samples"]["picture"],
        source_checks=orig["report"],
        turn_files=len(command_files),
        command_seconds=elapsed,
        repeat_inventory=True,
        original=ORIGINAL_HASH,
        bindings={
            str(k): hashfile(k)
            for k in [
                EXERCISE,
                ORIGINAL,
                *(
                    Path("research/reading_kit") / (stem + ".py")
                    for stem in ("replay", "export", "start")
                ),
            ]
        },
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as f:
        json.dump(check, f, ensure_ascii=False, indent=1, allow_nan=False)
        f.write("\n")
    print("detached", orig["report"], check["loopback_streams"], hashfile(target))


if __name__ == "__main__":
    if sys.argv[1] == "--detached":
        detached(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
    else:
        main(*sys.argv[1:])
