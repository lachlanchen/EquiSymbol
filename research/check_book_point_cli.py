"""Reopen both returned physical strips from four genuine CLI calls."""

from pathlib import Path
import json
import resource
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from radial.build_address import PIN, MODELS
from radial.ilm.address import Reader
from radial.stream_folio import Folio
from radial.stream_ink_sheet import unpack
from research import emit_book_point as run
from research.emit_book_point import check

MODEL = MODELS / "predict.safetensors"
PUB = run.HOME / "portable"
OUTPUT = PUB / "cli.json"


def verify(directory, info, proof, reference):
    check(info == run.read(directory / "reply.json") and info["weights"] == PIN, "CLI record")
    check(
        proof.request == info["request"] == reference["visual"] and proof.source == info["source"],
        "original request or source",
    )
    check(info["present"] == proof.present, "presence")
    arm = reference["arms"]["predict"]
    files = {}
    drift = 0
    for j, k in enumerate(("first", "second")):
        target = arm["parts"][j]
        part = getattr(proof, k)
        observed = info[k]
        check(observed["abstained"] == (target is None) == (part.answer is None), "abstention")
        for tag, key, reference_key in (
            ("probability", "probability", "posterior"),
            ("absence_probability", "absent_probability", "absent"),
        ):
            check(observed[tag] == getattr(part, key), "between-process score")
            drift = max(drift, abs(observed[tag] - arm[reference_key][j]))
        if target is None:
            check(observed["position"] is None and arm["index"][j] == -2, "absent")
            continue
        choice = [target["start"], target["width"]]
        check(observed["position"] == choice == list(part.position), "address")
        data = {}
        for ext in (".png", ".html", ".bin"):
            name = k + ext
            data[ext] = (directory / name).read_bytes()
            files[name] = run.digest(data[ext])
        result = Folio.read(data[".png"])
        check(result == unpack(data[".html"]) == part.answer.visual, "different pixels")
        check(result.fingerprint == target["visual"] == observed["visual"], "frozen visual")
        check(data[".bin"].hex() == target["packet"] == part.answer.copy.packet.hex(), "address code")
    check(
        set(p.name for p in directory.iterdir()) == set(files) | {"reply.json"}
        and files == info["files"],
        "inventory",
    )
    check(drift < 1e-4, "posterior")
    return dict(files=files, returned=len(files) // 3, max_drift=drift)


def case(label, root, model, src, key, reference, field):
    path = root / (label + str(reference["positive"]))
    args = [
        sys.executable,
        "-m",
        "radial.ilm.locate",
        "--weights",
        str(MODEL),
        "--sha256",
        PIN,
        "--source-image",
        str(src),
        "--question",
        key,
        "--output",
        str(path),
    ]
    t = perf_counter()
    p = subprocess.run(args, stdout=subprocess.PIPE, check=True, timeout=120)
    seconds = perf_counter() - t
    info = json.loads(p.stdout)
    durations = []
    for i in range(6):
        start = perf_counter()
        answer = field.ask(key)
        durations.append(perf_counter() - start)
        if i == 0:
            first = answer
        check(first == answer, "changed repeated request")
    return dict(
        split=label,
        positive=reference["positive"],
        photo=run.sha(src),
        request=info["request"],
        source=info["source"],
        child_wall_s=seconds,
        child_measured_s=info["seconds"],
        field_size=len(field.tape),
        query_s=durations,
        median_s=statistics.median(durations[1:]),
        **verify(path, info, answer, reference),
    )


def main(pin):
    start = run.begin()
    check(not OUTPUT.exists(), "existing CLI release")
    release, ports = run.emitted(pin)
    check(release["bindings"]["cards"]["predict"]["weights"] == PIN, "original fit")
    t = perf_counter()
    model = Reader.load(MODEL, PIN)
    load = perf_counter() - t
    images = []
    cases = []
    with TemporaryDirectory() as tmp, run.fitz.open(run.AYTO) as doc:
        root = Path(tmp)
        for split in run.COHORT:
            pages = run.roster(run.sha(run.PREPARE), split)
            page = pages[0]
            leaf = page["pdf_page"]
            keys = {s["id"]: s["head"] for p in pages for s in p["entries"]}
            im = run.render(doc[leaf - 1], page)
            image = root / (split + ".png")
            im.save(image)
            source = image.read_bytes()
            t = perf_counter()
            field = model.page(source)
            measured = perf_counter() - t
            images.append(
                dict(split=split, rendered=page["source"], raw=run.sha(image), seconds=measured)
            )
            answers = list(run.unpack(ports[leaf]))
            for mode in (True, False):
                expected = next(r for r in answers if r["face"] == "ordinary" and r["positive"] == mode)
                cases.append(case(split, root, model, image, keys[expected["query"]], expected, field))
    check(len(cases) == 4 and run.sha(run.FREEZE) == pin, "closure")
    run.write(
        OUTPUT,
        dict(
            native=pin,
            plan=run.sha(PUB / "plan.md"),
            weights=PIN,
            programs={
                str(p): run.sha(p)
                for p in map(
                    Path,
                    (
                        "research/check_book_point_cli.py",
                        "radial/ilm/locate.py",
                        "radial/ilm/address.py",
                    ),
                )
            },
            load_s=load,
            pages=images,
            cases=cases,
            peak_child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            cost=run.cost(start),
        ),
    )
    print(run.sha(OUTPUT), [(r["returned"], r["median_s"]) for r in cases])


if __name__ == "__main__":
    main(*sys.argv[1:])
