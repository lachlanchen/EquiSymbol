"""Execute inside the installed package, with only the export and test inputs."""

from pathlib import Path
import contextlib
import io
import site
import json
import sys
from hashlib import sha256
from time import perf_counter

root, tree, inputs = [Path(k).resolve() for k in sys.argv[1:4]]
assert sys.flags.isolated and not root.is_relative_to(tree) and not Path.cwd().is_relative_to(tree)
sys.path[:0] = [str(root), site.getusersitepackages()]
opened = set()
denied = []


def monitor(event, args):
    if event == "open" and isinstance(args[0], str):
        file = Path(args[0]).resolve()
        if file.is_relative_to(root):
            opened.add(str(file.relative_to(root)))
        if file.is_relative_to(tree):
            denied.append("tree")
            raise RuntimeError("Unexpected access to project working tree")
    if event == "socket.connect":
        denied.append("connect")
        raise RuntimeError(event)


sys.addaudithook(monitor)
import torch  # noqa:E402
import equisymbol as eq  # noqa:E402
from equisymbol.choices import writer, chosen, print_bank  # noqa:E402
from equisymbol.feedback import readback  # noqa:E402
from equisymbol.__main__ import main  # noqa:E402

assert Path(eq.__file__).resolve().is_relative_to(root)
torch.set_num_threads(1)
folder = inputs / "export"
start = perf_counter()
model = writer(folder)
bank = print_bank(folder)
assert bank.digest == model.pen.choice_bank.digest
ready = perf_counter() - start


def cli(output, *args):
    sys.argv = ["equisymbol", "write", "--feedback", str(folder), *map(str, args), "--output", output]
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        main()
    target = Path(output)
    item = json.loads(buf.getvalue())
    assert item == json.loads((target / "answer.json").read_text("utf8"))
    for file, pin in item["files"].items():
        assert pin == sha256((target / file).read_bytes()).hexdigest()
    if item["cells"]:
        tape = model.stream((target / "answer.html").read_bytes())
        assert tape.visual == eq.Folio.read((target / "answer.png").read_bytes())
        assert tape.visual.fingerprint == item["visual"]
        if "rendered" in item:
            assert bank.resolve(tape.visual, (target / "choices.bin").read_bytes()) == tuple(
                None if r["action"] != "draw" else c.encode()
                for c, r in zip(item["rendered"]["cells"], item["origin"], strict=True)
            )
    return item


def test(r, i):
    prompt = r["prompt"]
    orig = model.stream(prompt)
    p = eq.Pieces.native(orig.projection.tokens())
    token = model.stream(p)
    ink = orig.blind()
    im = model.stream(orig.visual.framed())
    assert orig.visual == token.visual == ink.visual == im.visual and ink.projection.text is None
    t = perf_counter()
    answer = model.write(orig, maximum=r["cap"])
    seconds = perf_counter() - t
    assert model.stream(answer.sheet()).visual == answer.visual if len(answer.visual) else True
    selected = chosen(answer, bank)
    if selected.text is not None and len(selected.text):
        assert eq.Pieces.native(selected.tokens()).text == selected.text
    reading = readback(answer, minimum=0)
    for entry, project in ((token, True), (ink, False), (im, True)):
        again = model.write(entry, maximum=r["cap"], project=project)
        assert (
            again.visual == answer.visual and again.stop == answer.stop and again.origin == answer.origin
        )
        assert again.trace["events"] == answer.trace["events"]
        if project:
            assert reading == readback(again, minimum=0)
            assert answer.trace["choices"] == again.trace["choices"]
            if entry is token:
                assert again.projection == answer.projection
        else:
            assert "choices" not in again.trace and "reading" not in again.trace
            assert all(v is None for v in again.projection.cells)
    short = dict(
        cells=len(answer.visual),
        seconds=seconds,
        stop=answer.stop,
        choices=len(answer.trace["choices"]),
        unclaimed=len(answer.projection.holes),
        recovered=len(selected.holes) == 0,
        match=selected.text == reading,
    )
    if r["kind"] == "stock":
        short.update(visual=answer.visual.fingerprint, answer=reading, chosen=selected.text)
    else:
        short.update(
            same_gpu_ink=answer.visual.fingerprint == r["ink"],
            same_gpu_stop=answer.stop == r["stop"],
            same_gpu_choices=sha256(answer.trace["choices"]).hexdigest() == r["packet"],
            same_gpu_reading=sha256(reading.strip().encode()).hexdigest() == r["estimate"],
        )
    if i == 0:
        # A continuation is a new prediction from the actual emitted pictures.
        full = cli("entire", "--question", prompt, "--maximum", r["cap"], "--keep-choices")
        assert full["visual"] == answer.visual.fingerprint and full["estimate"]["text"] == reading
        assert (
            full["rendered"]["text"] == selected.text
            and full["projection"]["text"] == answer.projection.text
        )
        prefix = cli("prefix", "--question", prompt, "--maximum", 3, "--pictures-only")
        assert prefix["stop"] == "limit" and all(
            k not in prefix for k in ("projection", "rendered", "estimate")
        )
        assert "choices.bin" not in prefix["files"]
        native = Path("native.json")
        native.write_text(json.dumps(orig.projection.tokens()))
        continuation = cli(
            "suffix",
            "--question-tokens",
            native,
            "--maximum",
            r["cap"] - 3,
            "--prefix-stream",
            "prefix/answer.html",
            "--prefix-events",
            "prefix/events.json",
            "--keep-choices",
        )
        assert continuation["stop"] == answer.stop
        joined = tuple(
            c
            for d in ["prefix", "suffix"]
            for c in eq.Folio.read(Path(d + "/answer.png").read_bytes()).cells
        )
        assert joined == answer.visual.cells
        short.update(cli=True, rejoined=True)
    return short


rows = json.loads((inputs / "cases.json").read_bytes())
cases = [test(r, i) for i, r in enumerate(rows)]
# Supply one real page through automatic segmentation. Interchange the first and last distinct cells.
photo = (inputs / "book.png").read_bytes()
scanned = model.stream(photo)
a = 0
b = next(i for i in reversed(range(len(scanned))) if scanned.cells[i] != scanned.cells[a])
modified = scanned.replace(a, scanned.cells[b]).replace(b, scanned.cells[a])
assert modified.visual != scanned.visual and modified.projection.text is None
label = "What word is printed here?"
t = perf_counter()
first = model.write(label, scanned, maximum=16, project=False)
elapsed = perf_counter() - t
focus = first.trace["focus"]
nq = len(model.stream(label))
lo, hi = focus["ranges"]["source"][0]
s, e = focus["search"]["source"]["selected"]
assert 0 <= lo <= s < e <= hi <= len(scanned)
assert hi - lo == 4096 - 6 - nq and hi - lo < len(scanned)
assert focus["original"]["source"] == dict(size=len(scanned), visual=scanned.fingerprint)
span = model.read(label, scanned)
assert s == span.origin[0]["position"] and e == span.origin[-1]["position"] + 1
assert span.visual == eq.Folio(scanned.cells[s:e])
manual = model.write(label, eq.Folio(scanned.cells[lo:hi]), maximum=16, project=False)
assert first.visual == manual.visual and first.stop == manual.stop
assert first.trace["events"] == manual.trace["events"]
for j, (local, absolute) in enumerate(zip(manual.origin, first.origin, strict=True)):
    if local.get("field") == "source":
        assert absolute == dict(local, position=local["position"] + lo)
        assert scanned.cells[absolute["position"]] == first.visual.cells[j]
    else:
        assert local == absolute
other = model.write(label, modified, maximum=16, project=False)
visible = cli(
    "page",
    "--question",
    label,
    "--source-image",
    inputs / "book.png",
    "--maximum",
    16,
    "--pictures-only",
)
assert visible["visual"] == first.visual.fingerprint and visible["stop"] == first.stop
assert visible["trace"]["focus"] == focus and visible["origin"] == list(first.origin)
assert visible["source"] == scanned.fingerprint
assert "projection" not in visible and "rendered" not in visible
result = dict(
    cases=cases,
    ready=ready,
    cli_calls=4,
    forbidden=denied,
    picture=dict(
        source=sha256(photo).hexdigest(),
        count=len(scanned),
        input_changed=True,
        overflow=True,
        reader_matched=True,
        window_matched=True,
        question=label,
        focused_seconds=elapsed,
        focus=focus,
        selected_changed=focus["search"]["source"] != other.trace["focus"]["search"]["source"],
        range_changed=focus["ranges"] != other.trace["focus"]["ranges"],
        answer=first.visual.fingerprint,
        end=first.stop,
        lifted=sum(r.get("field") == "source" for r in first.origin),
        events_changed=first.trace["events"] != other.trace["events"],
        answer_changed=first.visual != other.visual,
        stop_changed=first.stop != other.stop,
    ),
    files=sorted(x for x in opened if "models/" in x),
    torch=torch.__version__,
)
assert not denied
print(json.dumps(result, ensure_ascii=False, allow_nan=False))
