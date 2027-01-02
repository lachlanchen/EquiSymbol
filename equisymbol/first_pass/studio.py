"""Select sequential restoration for a new workspace. Keep the existing readers."""

from contextlib import contextmanager
import fcntl
import json
import os


def extension(original, wide, net, table):
    """Use the temporary embedding required during this same startup."""
    import torch
    from torch.nn import functional as F
    from equisymbol.full_script.model import Extension

    if (
        net.shape.choices != original.abc.count
        or net.shape.rows != original.abc.width
        or wide.abc.paths[: original.abc.count] != original.abc.paths
    ):
        raise ValueError("Vocabulary does not match the existing model")
    if (
        table.dtype != torch.bfloat16
        or tuple(table.shape) != (151936, 2560)
        or table.device.type != "cpu"
    ):
        raise ValueError("Unexpected source embedding")
    seeds = wide.abc.seeds[original.abc.count : wide.abc.count]
    ids = sorted({k for path in seeds for k in path})
    selected = table.index_select(0, torch.tensor(ids))
    address = {k: j for j, k in enumerate(ids)}
    flat = torch.tensor([address[k] for path in seeds for k in path])
    lengths = torch.tensor([len(path) for path in seeds])
    offsets = F.pad(lengths.cumsum(0)[:-1], (1, 0))
    rows = F.embedding_bag(flat, selected.float(), offsets, mode="mean").bfloat16()
    direct = torch.stack(
        [selected[[address[k] for k in path]].float().mean(0) for path in seeds]
    ).bfloat16()
    if not torch.equal(direct, rows) or not torch.isfinite(rows).all():
        raise ValueError("Inconsistent inherited rows")
    writer = Extension(net, rows.to(net.output.device))
    if writer.shape.rows != wide.abc.width:
        raise ValueError("Unassigned input rows")
    return writer


def assemble(device):
    """Use the same configuration and calibration as Engine.load."""
    from safetensors.torch import load_file
    from equisymbol.phrase_ink import runtime as rt
    from . import body

    chosen = json.loads(
        rt.require(
            rt.ROOT / "evidence/stream-v1/phrase-ink/choice.json", rt.CHOICE
        ).read_bytes()
    )
    if chosen.get("method") != "adapted_run" or not chosen.get("updated"):
        raise ValueError("Unexpected calibration choice")
    desc = json.loads(
        rt.require(
            rt.ASSETS / "ink-translation/visual-runs.json", rt.SOURCE
        ).read_bytes()
    )
    reader = rt.Input(desc)
    abc = rt.open_alphabet(rt.ASSETS)
    net, table = body.load(abc, device=device)
    delta = rt.require(rt.ASSETS / "phrase-ink/residual.safetensors", rt.DELTA)
    net.load_delta(load_file(str(delta)))
    net.enable(True)
    return rt.Engine(reader, abc, net, chosen["chosen"]), table


def mount(original, table):
    """Initialise the standard desk once and install the verified wide rows."""
    from equisymbol.letter_parts import desk as latin
    from equisymbol.pictured_reading import desk as printed
    from equisymbol.answer_runs import decoder, desk
    from equisymbol.full_script import alphabet

    class Local(latin.Desk):
        def __init__(self, original, table):
            # Only the construction of the first extension changes. Additional
            # cameras, when requested, use their original independent checks.
            desk.Desk.__init__(self, original)
            self.standard = self.pen
            old = self.standard.tape
            wide = alphabet.expand(old)
            fitted = extension(old, wide, self.standard.net, table)
            self.larger = decoder.Writer(wide, fitted)
            self.alphabet = alphabet.manifest(old, wide)
            if self.alphabet["tiles"] != printed.ADDRESS_TABLE:
                raise ValueError("The writing shapes changed")
            self._option = printed.DEFAULT
            self.letters = None

    return Local(original, table)


def make(reader):
    # Drop the last reference to the temporary table before accepting input.
    from equisymbol.phrase_ink.desk import Desk
    from equisymbol.studio_ink import desk
    from equisymbol.glyph_studio import profile, numerals

    writer, table = assemble("cuda")
    base = mount(Desk(reader, writer), table)
    return numerals.Studio(desk.Studio(base), profile.DRAWINGS)


@contextmanager
def session(use_writer=True):
    from equisymbol import glyph_studio

    if not use_writer:
        with glyph_studio.session(False) as small:
            yield small
        return

    import torch
    from research.vision_paths import gpu_lock
    from equisymbol.coherent_reading.reader import Reader

    glyph_studio.profile.enable()
    torch.set_num_threads(1)
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0") != "0":
        raise ValueError("Select GPU 0 for the calibrated writer")
    with gpu_lock().open("a+b") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("The project GPU is busy") from exc
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("The writer needs a CUDA device with bfloat16 support")
        free, total = torch.cuda.mem_get_info(0)
        if free < 14 << 30 or free < 0.85 * total:
            raise ValueError("The writer needs 14 GiB of free GPU memory")
        torch.cuda.set_per_process_memory_fraction(min(0.9, (16 << 30) / total), 0)
        torch.set_float32_matmul_precision("high")
        with Reader() as reader:
            yield make(reader)


def factory(ready, features):
    from equisymbol.field_studio.workspace import Workspace

    if ready.app is not None or ready.closed:
        raise RuntimeError("A new workspace is required")
    ready.factory = session
    return Workspace(ready, features)
