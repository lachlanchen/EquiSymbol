"""English input and Chinese writing, with physical boundaries for every decision."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
from safetensors.torch import load_file

from equisymbol.ink_translation import addresses as a
from equisymbol.ink_translation.reading import Input
from equisymbol.ink_translation.runtime import ROOT, MAX_PARTS, Result, require
from equisymbol.following_ink.runs import fields
from equisymbol.following_ink.runtime import align
from equisymbol.paired_stream import PairedStrip
from . import alphabet, restore, write

ASSETS = ROOT / ".local/stream-v1"
SOURCE = "0f96449fc0885049645d40292d783728942a3c155683ef510b4cf0b5c120aa92"
BANK = "5f9e1fa7f75ff51265fade8bacd8d2f2bf41f5f951cda69fee0531ce6d73f8c3"
DELTA = "67a89c936b9744458a513e76560cfd361ea9bd571eed28ee2c7459709e0fcf04"
CHOICE = "83daf2037e671d9f0576c9dcdea759547365e54bf3b80bf4ad24a90593d7db03"


def open_alphabet(root=ASSETS):
    table = require(root / "phrase-ink" / "alphabet.json", BANK)
    return alphabet.Alphabet(json.loads(table.read_bytes()))


def shortlist(branches, ink, logits, room, winner, top, p):
    """Three competing complete runs and the mass of their first visible mark.

    Use the very row from generation. Never decode an answer a second time.
    """
    v = np.asarray(logits, dtype=np.float64).copy()
    if room < branches.maximum:
        v[branches.lengths > room] = -np.inf
    v -= v[top]
    np.exp(v, out=v)
    v /= v.sum()
    if abs(v[winner] - p) > 1e-10:
        raise ValueError("Invalid selected mass")
    first = np.bincount(branches.first, v)
    # Include deterministic equalities at the cutoff in address order.
    ranked = []
    used = v.copy()
    for _ in range(4):
        k = int(used.argmax())
        if used[k] <= 0:
            break
        ranked.append(k)
        used[k] = 0
    order = [winner] + [i for i in ranked if i != winner][:3]
    result = []
    for k in order:
        packet = ink.packet(branches.paths[k])
        result.append(
            dict(
                id=k,
                run=ink.display(packet) if packet else "",
                mass=float(v[k]),
                first=float(first[branches.first[k]]),
            )
        )
    return result


class Engine:
    def __init__(self, reader, abc, net, rule="run"):
        self.reader = reader
        self.ink = reader.ink
        self.net = net
        self.abc = abc
        self.rule = rule
        self.branches = write.Branches(abc.paths)
        self.sha = DELTA

    @classmethod
    def load(cls, *, assets=ASSETS, base=alphabet.DIRECTORY, device="cuda"):
        chosen = json.loads(
            require(
                ROOT / "evidence/stream-v1/phrase-ink/choice.json", CHOICE
            ).read_bytes()
        )
        if chosen.get("method") != "adapted_run" or not chosen.get("updated"):
            raise ValueError("Unexpected calibration choice")
        desc = json.loads(
            require(assets / "ink-translation/visual-runs.json", SOURCE).read_bytes()
        )
        reader = Input(desc)
        abc = open_alphabet(assets)
        net = restore.restore(abc, device=device, root=base)
        delta = require(assets / "phrase-ink/residual.safetensors", DELTA)
        net.load_delta(load_file(str(delta)))
        net.enable(True)
        return cls(reader, abc, net, chosen["chosen"])

    def recover(self, packet, trace):
        if (sha256(packet).hexdigest() if packet else None) != trace["output_sha256"]:
            raise ValueError("Different reply")
        widths = [v["end"] - v["start"] for v in trace["runs"]]
        ids = self.abc.recover(self.ink, packet, widths)
        offset = 0
        for k, v in zip(ids, trace["runs"], strict=True):
            if v["start"] != offset or k != v["written"]:
                raise ValueError("Wrong decision boundary")
            offset = v["end"]
        if offset != trace["glyphs"]:
            raise ValueError("Missing reply glyphs")
        return ids

    def respond(self, packet, *, multiple=True, replace=None, progress=None):
        """A replacement is (zero-based run, EQR, optional original prefix digest)."""
        start = perf_counter()
        source, offsets = align(self.ink, PairedStrip.loads(packet).reading)
        if all(k in (a.SPACE, a.LOST) for k in source):
            raise ValueError("Supply readable English print")
        spans = list(fields(source, self.reader.table))
        if len(spans) > MAX_PARTS or not multiple and len(spans) != 1:
            raise ValueError("Use a shorter passage or enable section breaks")
        runs = []
        marks = []
        parts = []
        digest = sha256(packet)
        initial = digest.hexdigest()
        edited = 0
        for part, (lo, hi) in enumerate(spans):
            line = self.abc.read(source[lo:hi])
            trace = []
            base = len(marks)
            digest.update(b"part" + part.to_bytes(2, "little"))

            def observe(i, step, room, row, choice):
                proposed, top, p, peak = choice
                if i or step != len(trace):
                    raise ValueError("Unexpected writing order")
                digest.update(proposed.to_bytes(4, "little"))
                options = shortlist(
                    self.branches, self.ink, row, room, proposed, top, p
                )
                trace.append(
                    dict(
                        proposed=proposed,
                        best=top,
                        choices=options,
                        prefix=digest.hexdigest(),
                        room=room,
                    )
                )

            def commit(i, step, proposed):
                nonlocal edited
                if not proposed:
                    return None
                use = proposed
                image = None
                if replace is not None and replace[0] == len(runs):
                    _, image, expected = replace
                    if expected is not None and expected != trace[-1]["prefix"]:
                        raise ValueError(
                            "The draft changed before this point. Read the source again."
                        )
                    path = tuple(self.ink.reopen(image))
                    use = self.abc.indices.get(path)
                    if not use or use == proposed or len(path) > trace[-1]["room"]:
                        raise ValueError(
                            "Use a different, complete visual run that fits"
                        )
                    edited += 1
                low = len(marks)
                path = self.abc.paths[use]
                for k in path:
                    if progress is not None:
                        progress(len(marks), self.ink.mark(k))
                    marks.append(k)
                actual = self.ink.packet(path)
                runs.append(
                    dict(
                        **trace[-1],
                        part=part,
                        start=low,
                        end=len(marks),
                        written=use,
                        reading=self.ink.display(actual),
                    )
                )
                return image

            result = write.write(
                self.net,
                self.abc,
                self.branches,
                self.ink,
                [line],
                self.rule,
                override=commit,
                observe=observe,
            )[0]
            if marks[base:] != result["actions"]:
                raise ValueError("Different streamed marks")
            terms = trace[-1] if result["stop"] == "eos" else None
            parts.append(
                dict(
                    source_marks=[lo, hi],
                    target_marks=[base, len(marks)],
                    steps=len(trace),
                    inputs=len(line),
                    stop=result["stop"],
                    empty=not bool(result["text"].strip()),
                    end_action=terms,
                )
            )
        if replace is not None and edited != 1:
            raise ValueError("No run at this position before the writer stopped")
        out = self.ink.packet(marks)
        text = self.ink.display(out) if out else ""
        report = dict(
            weights=self.sha,
            body=alphabet.REVISION,
            choice=CHOICE,
            mode=self.rule,
            parameters=self.net.count(),
            input_sha256=initial,
            device=str(self.net.output.device),
            parts=parts,
            runs=runs,
            edited=edited,
            complete=all(z["stop"] == "eos" and not z["empty"] for z in parts),
            glyphs=len(marks),
            source_marks=len(source),
            source_cells=offsets,
            unknown_english=source.count(a.LOST),
            output_sha256=sha256(out).hexdigest() if out else None,
        )
        self.recover(out, report)
        report["seconds"] = perf_counter() - start
        return Result(out, text, report)
