"""Read original-resolution strokes again using the answer as a visual cue."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
import json
import numpy as np
import cv2
import torch
from radial.stream_folio import Glyph, Folio
from . import read_with_evidence as base
from .read_with_evidence import arguments, invoke
from .visual_dialogue import return_original as match
from .visual_dialogue.answer_scene import (
    photograph,
    printed,
    overview,
    region,
    print_location,
    regional_evidence,
    field,
    reading,
    location,
    select,
    digest,
    ink,
    Return,
)

RECEIPT = Path("evidence/stream-v1/return-original/fit.json")


def restore(device, pin):
    raw = RECEIPT.read_bytes()
    if digest(raw) != pin:
        raise ValueError("Incorrect matcher receipt")
    fit = json.loads(raw)
    if fit["discarded"] or fit["steps"] != fit["total_steps"] or fit["stage"] != "fit":
        raise ValueError("Incomplete matcher")
    comparator = match.load(sha=fit["weights"], device=device)
    if sum(p.numel() for p in comparator.parameters()) != fit["parameters"]:
        raise ValueError("Changed matcher")
    return comparator, fit["parameters"], fit["weights"]


class Reader(base.Reader):
    """One writer, one spatial field and a conditional comparison on the original."""

    def __init__(self, engine, device, *, policy_sha256=None):
        super().__init__(engine, device, policy_sha256=policy_sha256)
        from .return_release import FIT

        self.compare, self.count, self.sha = restore(device, FIT)
        self.fit = FIT

    @property
    def about(self):
        meta = super().about
        components = dict(meta["components"], original=self.count)
        return dict(
            meta,
            components=components,
            parameters=sum(components.values()),
            comparison_sha256=self.sha,
            comparison_fit=self.fit,
        )

    def evidence(self, *parts, page):
        with self._gate.turn(ink=True):
            return read(
                self._ink,
                self._word,
                self.locator,
                self.compare,
                self._ink.compose(*parts),
                page,
                self.about,
            )


@contextmanager
def opened(device="0", folder=None, *, policy_sha256=None):
    with base.desk.visual_desk.desk.opened(device, folder) as engine:
        yield Reader(
            engine,
            "cpu" if device == "cpu" else "cuda:" + device,
            policy_sha256=policy_sha256,
        )


@torch.inference_mode()
def read(writer, edges, eye, comparator, prompt, page, about):
    """Call under the common model lock and active Ink adaptation."""
    if edges.reader is not writer or edges.mode != "distribution":
        raise ValueError("Use the writer and its learned edge distribution")
    original = photograph(page)
    query, appended = printed(prompt)
    sample = overview(original)
    req = region.request(writer.proc, sample, query)
    answer, features, hw = region.scan(writer.net, req, limit=32)
    raw = print_location.raw(edges.net, regional_evidence.prepare(features, hw), hw)
    atoms = print_location.edges(raw, hw)
    scene = field.inspect(eye.net, original)
    if tuple(scene.view) != sample.size:
        raise ArithmeticError("Inconsistent photo views")
    # Only anonymous visible writing crosses from the answer to the locator.
    strip = reading.opaque(answer.displayed.payload)
    seen, cue = field.observe(eye.net, scene, strip, "answer")
    log = location(scene.boxes, original.size, *atoms, eye.net.sites.device)
    chosen, control = select(scene, cue, log)
    initial = chosen
    first = (scene.blank.astype(np.float64) + cue.astype(np.float64)) + 1.35 * log
    second = match.Page(comparator, match.g.gray(original), scene.boxes)
    found = second.find(first, match.g.marks(strip))
    if found.base != initial["choice"]:
        raise ArithmeticError("Initial rank mismatch")
    index = found.winner
    chosen = dict(
        choice=index, box=scene.boxes[index].tolist(), site=int(scene.ids[index])
    )
    glyph = Glyph.from_image(original.crop(tuple(chosen["box"])))
    trace = chosen | dict(
        map_only=control,
        initial=initial,
        re_read=found.compact(),
        moved=chosen["box"] != initial["box"],
        changed=control["box"] != chosen["box"],
        source=ink.visual_hash(original),
        size=list(original.size),
        view=list(sample.size),
        glyph=glyph.digest,
        appended=appended,
        request=ink.visual_hash(query.picture()),
        first=digest(features.astype("<f2", copy=False).tobytes()),
        distribution=digest(raw.astype("<f4", copy=False).tobytes()),
        grid=list(hw),
        packet=digest(answer.displayed.payload),
        answer_strip=digest(seen.tobytes()),
        active=bool((seen < 238).any()),
        sites=len(scene.ids),
        word_model=edges.pin,
        optical_model=eye.pin,
    )
    return Return(prompt, query, original, answer, Folio((glyph,)), trace, about)


def main(argv=None):
    a = arguments(sys.argv[1:] if argv is None else argv)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    with opened(a.device, a.folder, policy_sha256=a.policy_sha256) as model:
        if a.serve:
            from .evidence_room import Room

            with Room(model, a.port if a.port is not None else 8198) as room:
                print(f"http://127.0.0.1:{room.server_port}/", flush=True)
                try:
                    room.serve_forever()
                except KeyboardInterrupt:
                    pass
            return
        result = invoke(model, a)
        info = result.save(a.out)
        summary = dict(
            glyphs=str(a.out / "answer.eqg"),
            image=str(a.out / "answer.png"),
            text=info.get("option_text", info.get("text")),
            stop=info.get("stop"),
        )
        if a.evidence:
            summary.update(
                evidence=str(a.out / "evidence.eqg"),
                crop=str(a.out / "evidence.png"),
                initial=info["trace"]["initial"]["box"],
                visited=info["trace"]["re_read"]["visited"],
                marked=str(a.out / "marked.png"),
                box=info["trace"]["box"],
                notice=info["notice"],
            )
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
