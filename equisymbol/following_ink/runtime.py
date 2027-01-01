"""Read both streams of a physical writer and account for each visible decision.

The source has one position per normalized mark in Surface.english. Offsets into
the original uncompressed strip are retained separately. Text is derived only
after glyph reentry. A caller can replace a cell before reentry.
"""

from hashlib import sha256
from pathlib import Path
import json
import time

import torch
from safetensors.torch import load_file

from equisymbol.paired_stream import PairedStrip
from equisymbol.ink_translation import addresses as a
from equisymbol.ink_translation.runtime import Result, require, MAX_PARTS, ROOT
from equisymbol.ink_translation.reading import Input
from .model import Writer, Shape
from .runs import English, fields
from .write import write


STUDY = ROOT / "evidence/stream-v1/following-ink"
ASSETS = ROOT / ".local/stream-v1"
DEFAULT = STUDY / "installed.json"


def align(surface, layer):
    """Keep source cell offsets across trimmed or coalesced blanks."""
    cells = layer.cells
    offsets = []
    kept = bytearray()
    gap = None
    for i, v in enumerate(cells):
        x = surface.ascii.get(a.pixels(v), a.LOST)
        if x == a.SPACE:
            if kept and gap is None:
                gap = i
            continue
        if gap is not None:
            kept.append(a.SPACE)
            offsets.append(gap)
            gap = None
        offsets.append(i)
        kept.append(x)
    if bytes(kept) != surface.english(layer):
        raise ValueError("Source glyph addresses changed")
    return bytes(kept), offsets


class Trace:
    """One record per actual selection including stop, before any user edit."""

    def __init__(self):
        self.rows = []

    def __call__(self, step, page, result, winner, running, plain, joined):
        if winner.numel() != 1 or step != len(self.rows):
            raise ValueError("Expected the next mark of one sequence")
        # Use the two actual distributions from this step. Do not rerun a prefix.
        gate = result.mix.float().sigmoid() * result.source.present[:, None]
        conditional = result.positions[0, 0].float().softmax(-1)
        positions = conditional * result.source.addresses[0].eq(winner.reshape(()))
        probs = joined[0, 0]
        key = winner.reshape(()) - 1
        alternatives = probs.topk(2).values
        generated = plain[0, 0, key]
        scalars = torch.stack(
            (
                winner.reshape(()).float(),
                probs[key],
                1 + plain[0, 0].argmax().float(),
                generated,
                gate.reshape(()),
                alternatives[0] - alternatives[1],
            )
        )
        self.rows.append(torch.cat((scalars, positions)))

    def finish(self, answer, base, offsets):
        post = list(answer.actions)
        if answer.stop == "eos":
            post.append(a.STOP)
        decisions = []
        for values, taken in zip(
            torch.stack(self.rows).cpu().tolist(), post, strict=True
        ):
            x, p, prior, gen, gate, margin, *marks = values
            if len(marks) != len(offsets) or not (0 < p <= 1.000001):
                raise ValueError("An incoherent writing decision")
            source = [
                (offsets[i], gate * v / p) for i, v in enumerate(marks) if v and gate
            ]
            fraction = sum(q for _, q in source)
            if abs(fraction + (1 - gate) * gen / p - 1) > 3e-5:
                raise ValueError("The two routes do not sum to the emitted probability")
            decisions.append(
                dict(
                    proposed=int(x),
                    written=int(taken),
                    probability=p,
                    margin=margin,
                    gate=gate,
                    generator_choice=int(prior),
                    generator_probability=gen,
                    source_share=fraction,
                    source=source,
                )
            )
        if sum(v["written"] != v["proposed"] for v in decisions) != answer.edited:
            raise ValueError("The intervened marks were not recovered")
        if answer.stop == "eos":
            final = decisions.pop()
            if final["written"] != a.STOP or final["source"]:
                raise ValueError("A stop cannot be copied")
        else:
            final = None
        for i, v in enumerate(decisions):
            v["index"] = base + i
        return decisions, final


class Engine:
    def __init__(self, description, spec, writer, digest):
        self.reader = Input(description)
        self.ink = self.reader.ink
        self.english = English(spec)
        self.writer = writer.eval().requires_grad_(False)
        self.sha = digest
        self.parameters = sum(p.numel() for p in writer.parameters())

    @classmethod
    def load(cls, *, device="cpu", assets=ASSETS, index=DEFAULT, trial=False):
        item = json.loads(Path(index).read_bytes())
        if not item["verified"] or (not item["eligible"] and not trial):
            raise ValueError("An evaluated draft release is required")
        home = Path(assets) / "following-ink"
        formats = require(
            Path(assets) / "ink-translation/visual-runs.json", item["vocabulary"]
        )
        vocab = require(home / "addresses.json", item["bank"])
        weights = require(home / "writer.safetensors", item["weights"])
        desc = json.loads(formats.read_bytes())
        spec = json.loads(vocab.read_bytes())
        with torch.device("meta"):
            writer = Writer(Shape(len(spec["seed"])))
        state = load_file(str(weights), device=str(device))
        writer.load_state_dict(state, strict=True, assign=True)
        writer.geometry()
        value = cls(desc, spec, writer, item["weights"])
        if value.parameters != item["parameters"]:
            raise ValueError("Incomplete writing model")
        return value

    @torch.inference_mode()
    def respond(self, packet, *, multiple=True, replace=None, progress=None):
        t = time.perf_counter()
        raw = PairedStrip.loads(packet)
        source, origins = align(self.ink, raw.reading)
        if all(m in (a.SPACE, a.LOST) for m in source):
            raise ValueError("Supply readable English print")
        spans = list(fields(source, self.reader.table))
        if len(spans) > MAX_PARTS or not multiple and len(spans) != 1:
            raise ValueError("Choose a shorter passage or enable section breaks")
        ends = []
        sequence = []
        edited = 0
        trace = []
        for start, end in spans:
            base = len(sequence)

            def observe(i, j, mark):
                if replace is not None:
                    mark = replace(base + j, mark)
                if progress is not None:
                    progress(base + j, mark)
                return mark

            step = Trace()
            line = self.english.encode(source[start:end])
            value = write(self.writer, self.ink, [line], replace=observe, trace=step)[0]
            edited += value.edited
            if value.packet:
                confirmed = self.ink.reopen(value.packet)
                if confirmed != list(value.actions):
                    raise ValueError("Changed glyphs after writing")
                sequence.extend(confirmed)
            details, stop = step.finish(value, base, origins[start:end])
            trace.extend(details)
            ends.append(
                dict(
                    source_marks=[start, end],
                    target_marks=[base, len(sequence)],
                    inputs=len(line.keys),
                    stop=value.stop,
                    empty=not bool(value.text.strip()),
                    edits=value.edited,
                    end_action=stop,
                )
            )
        output = self.ink.packet(sequence)
        if output and self.ink.reopen(output) != sequence:
            raise ValueError("Cannot reopen the final strip")
        if sequence != [v["written"] for v in trace]:
            raise ValueError("Unrecorded glyph")
        text = self.ink.display(output) if output else ""
        summary = dict(
            weights=self.sha,
            parameters=self.parameters,
            device=str(self.writer.output.device),
            input_sha256=sha256(packet).hexdigest(),
            source_marks=len(source),
            source_cells=origins,
            unknown_english=source.count(a.LOST),
            parts=ends,
            edited=edited,
            complete=all(v["stop"] == "eos" and not v["empty"] for v in ends),
            output_sha256=sha256(output).hexdigest() if output else None,
            glyphs=len(sequence),
            seconds=time.perf_counter() - t,
            provenance=trace,
        )
        return Result(output, text, summary)
