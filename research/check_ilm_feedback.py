"""Build and use the public API without access to the research tree or training corpus."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys
from hashlib import sha256
from time import perf_counter

from research import measure_ilm_choices as measure, check_ilm_readers as builder
from research.stream_legend import sha, read, write

audit = measure.test
gen = audit.gen
prior = builder.prior
OUT = gen.registry.PUBLIC / "interface.json"
PROBE = Path("research/probe_ilm_feedback.py")
PIN = "4bd514de40638c7bea38ba0b9ea87b18c0d0f2a8d84603d39753ea62810530d7"
STOCK = (
    "Translate into English.\n这是一张图片。",
    "请翻译成中文。\nThe river flows east.",
    "What is the capital of France?",
    "水字最早是什么形状？",
    "What does the prefix un- mean in English?",
    "What is twelve plus five?",
)


def collect(pin):
    assert sha(audit.PUBLIC / "verification.json") == PIN
    result = read(measure.OUT)
    assert read(audit.PUBLIC / "verification.json")["result"] == sha(measure.OUT)
    f, q = audit.verify(result["freeze"])
    assert f["bindings"]["external"] == pin
    current = gen.load_rows(audit.LOCAL / audit.FILES[0], f["files"][audit.FILES[0]])
    view = measure.past()
    inputs, refs = measure.score.authenticated(pin)
    assert q == inputs
    unique = set()
    rows = [dict(kind="stock", prompt=x, cap=64) for x in STOCK]
    for item, g, word, out in zip(q, refs, current, view, strict=True):
        cohort = g["corpus"] + "_" + g["direction"]
        if cohort in unique:
            continue
        assert len(rows) < 10 and item["id"] == g["id"] == word["id"] == out["id"]
        original = out["outputs"]["address"]
        assert original["answer"]["valid"]
        unique.add(cohort)
        rows.append(
            dict(
                kind=cohort,
                prompt=item["prompt"],
                cap=192,
                ink=original["ink"],
                stop="limit" if original["answer"]["stop"] == "cap" else original["answer"]["stop"],
                estimate=sha256(original["answer"]["text"].encode()).hexdigest(),
                packet=sha256(bytes.fromhex(word["pack"])).hexdigest(),
            )
        )
    assert len(rows) == 10
    return rows


def main(pin):
    if not __debug__ or OUT.exists():
        raise ValueError("One new interface receipt")
    start = perf_counter()
    cpu = gen.registry.cpu()
    with TemporaryDirectory(dir=prior.TREE.parent) as tmp:
        data = Path(tmp)
        wheel = builder.build(data, 1)
        pkg = data / "installed"
        prior.spawn(
            [
                *builder.PIP,
                "install",
                "--no-deps",
                "--no-index",
                "--no-compile",
                "--target",
                str(pkg),
                str(wheel),
            ],
            data,
        )
        archive = prior.inspect(wheel, pkg)
        print("installed", archive["sha256"], flush=True)
        original = prior.roster(prior.BOOK, "fit")[0]
        with prior.fitz.open(prior.AYTO) as doc:
            prior.render(doc[original["pdf_page"] - 1], original).save(data / "book.png")
        assert sha(data / "book.png") == read(builder.BASE / "isolation.json")["inputs"]["photo"]
        folder = data / "export"
        folder.mkdir()
        weights = {}
        for name in ("writer.safetensors", "projection.safetensors"):
            os.link(gen.redraw.FOLDER / name, folder / name)
            weights[name] = sha(folder / name)
        cases = collect(pin)
        write(data / "cases.json", cases)
        checks = prior.probe(pkg, data, PROBE)
        assert len(checks["cases"]) == len(cases) and not checks["forbidden"]
        assert all(
            "answer" not in r and "visual" not in r and "chosen" not in r for r in checks["cases"][6:]
        )
        receipt = dict(
            external=pin,
            choice=PIN,
            code=sha(Path(__file__)),
            probe=sha(PROBE),
            archive=archive,
            earlier_install=dict(
                sha256="a43591aa662ce131be96ff2681e6b1077b3f38786ac3649fc29c9023c56edd72",
                exit=1,
                failed_at="book query",
                reason="ValueError: Use 1 to 4096 complete positions",
                evidence="equisymbol-print-external-api.service",
                cpu_s=33.125,
                peak_B=1670959104,
                swap_B=0,
            ),
            weights=weights,
            inputs=sha(data / "cases.json"),
            prompts=STOCK,
            order=[x["kind"] for x in cases],
            **checks,
        )
    cost = gen.registry.receipt(cpu, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 3600
    write(OUT, dict(**receipt, cost=cost))
    print(sha(OUT), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
