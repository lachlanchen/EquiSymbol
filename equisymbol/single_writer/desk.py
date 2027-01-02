"""A shared writer for a dedicated local process.

Only the camera can vary with the page. The task switch has no weight loader.
Prompt and legality rules belong to the ordinary published task interfaces.
"""

from types import MappingProxyType, SimpleNamespace
from pathlib import Path
from hashlib import sha256
import sys

ADAPTER = "shared-courses/common.safetensors"
MODES = ("reader", "translation", "number", "work")


class Fixed:
    def __init__(self, digest):
        self.deltas = MappingProxyType({k: digest for k in MODES})

    def select(self, name):
        if name not in self.deltas:
            raise ValueError("Unknown visual writing task")
        # The API expects a task notification. There is no learned switch.


def configure(digest):
    from equisymbol.studio_ink import active

    if len(digest) != 64 or any(v not in "0123456789abcdef" for v in digest):
        raise ValueError("Supply the SHA-256 of a complete weight file")
    plan = {k: digest for k in ("number", "work")}
    if any(
        name in sys.modules
        for name in ("equisymbol.studio_ink.desk", "equisymbol.glyph_studio.profile")
    ):
        if active.WRITING != plan or active.SHARED is not None:
            raise RuntimeError("Start a dedicated process for the single writer")
    active.WRITING = plan
    active.SHARED = None
    active.GAPS = None


def weights(path, digest):
    from safetensors.torch import load
    import torch

    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("Incorrect common writing weights")
    params = load(payload)
    if (
        sum(v.numel() for v in params.values()) != 1474560
        or len(params) != 72
        or not all(torch.isfinite(v).all() for v in params.values())
    ):
        raise ValueError("Invalid learned writing parameters")
    return params


def assemble(eye, digest, base=None):
    """For a GPU-owning caller. The standalone session acquires the GPU first."""
    configure(digest)
    from equisymbol.answer_runs import tape, decoder
    from equisymbol.letter_parts import desk as latin
    from equisymbol.full_script import alphabet, model
    from equisymbol.studio_ink.desk import Studio
    from equisymbol.phrase_ink import runtime

    root = Path(base) if base is not None else runtime.ASSETS
    fixed = weights(root / ADAPTER, digest)
    surface = tape.checked(root / "ink-translation/visual-runs.json", tape.SOURCE)
    reader = runtime.Input(surface)
    abc = runtime.open_alphabet(root)
    net = tape.rotary(runtime.restore.restore(abc))
    net.load_delta(fixed)
    net.enable(True)
    net.eval()
    if net.count()["adapted"] != 1474560:
        raise ValueError("Wrong projected decoder")
    # Ordinary camera initialization without loading either specialist.
    body = latin.Desk(SimpleNamespace(reader=eye, writer=None))
    body.writer = runtime.Engine(reader, abc, net, "run")
    body.writer.sha = body.update = digest
    body.tasks = Fixed(digest)
    raw = tape.Tape(
        abc,
        body.writer.ink,
        tape.checked(tape.DIRECTORY / "tokenizer.json", tape.TOKEN),
    )
    body.standard = body.pen = decoder.Writer(raw, net)
    wider = alphabet.expand(raw)
    extension = model.Extension.install(raw, wider, net)
    body.larger = decoder.Writer(wider, extension)
    body.alphabet = alphabet.manifest(raw, wider)
    if body.alphabet["tiles"] != latin.ordinary.ADDRESS_TABLE:
        raise ValueError("Expanded glyph table changed")
    from equisymbol.glyph_studio.numerals import dispatch

    class WithProblems(Studio):
        def submit(self, page, operation, question=None, **options):
            return dispatch(super().submit, page, operation, question, **options)

    return Application(WithProblems(body), digest)


class Application:
    def __init__(self, studio, digest):
        self.studio = studio
        self.sha = digest
        self.writer = studio.writer
        self.net = self.writer.net

    def submit(
        self,
        page,
        operation,
        question=None,
        *,
        layout="rows",
        progress=None,
        temporary=False,
    ):
        if temporary:
            raise ValueError("Use the separate illustration reader for unencoded signs")
        result = self.studio.submit(
            page, operation, question, layout=layout, progress=progress, temporary=False
        )
        if operation != "read" and result.report.get("parameters") != self.sha:
            raise RuntimeError("Unrecognized task state")
        result.report["edition"] = "single-writer"
        return result
