"""Explain post-selection transcription drift without changing the released reader."""

import sys
from collections import Counter
import torch

from equisymbol.document_eye import observe, runtime
from . import evidence as e, pathways as p, study as z, grade, package
from .study import c


def array(cells):
    return torch.as_tensor(observe.flattened(cells), device="cuda")


def top(scores):
    ids = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :2]
    logits = torch.gather(scores, 1, ids)
    return ids.cpu().numpy(), logits.cpu().numpy()


def readings(net, crops, padded=False, reverse=False):
    for i in range(0, len(crops), 512):
        data = array(crops[i : i + 512])
        used = len(data)
        if padded:
            extra = data[:1].expand(512 - used, -1, -1)
            data = torch.cat((data, extra))
        if reverse:
            scores = net.logits(data.flip(0)).flip(0)[:used]
        else:
            scores = net.logits(data)[:used]
        ids, values = top(scores)
        yield i, data[:used], ids, values, scores


def probe(net, tape, ids, original, labels):
    pieces = tape.stream(ids)
    previous = original[ids]
    small, fixed, back = [], [], []
    observations = []
    for group in zip(
        readings(net, pieces),
        readings(net, pieces, True),
        readings(net, pieces, True, True),
        strict=True,
    ):
        (at, data, topk, values, scores), pad, rev = group
        assert at == pad[0] == rev[0]
        assert torch.equal(data, pad[1]) and torch.equal(data, rev[1])
        small.extend(topk[:, 0])
        fixed.extend(pad[2][:, 0])
        back.extend(rev[2][:, 0])
        for ix, j in enumerate(topk[:, 0]):
            if j == previous[at + ix]:
                continue
            pos = ids[at + ix]
            start = pos // 512 * 512
            near = tape.stream(range(start, min(start + 512, len(tape))))
            full = next(readings(net, near))
            k = pos - start
            assert torch.equal(data[ix], full[1][k])
            assert previous[at + ix] == full[2][k, 0]
            original_scores = full[4][k]
            smaller = scores[ix]
            a, b = int(previous[at + ix]), int(j)
            observations.append(
                dict(
                    pixels_identical=True,
                    full=len(near),
                    subset=len(data),
                    absolute=float((original_scores - smaller).abs().max()),
                    margin_before=float(original_scores[a] - original_scores[b]),
                    margin_after=float(smaller[b] - smaller[a]),
                    padded_old=bool(pad[2][ix, 0] == a),
                    padded_new=bool(pad[2][ix, 0] == b),
                    same_top_two=bool(set(topk[ix]) == set(full[2][k])),
                )
            )

    def spelling(which):
        return "".join(labels[int(n)] for n in which)

    measure = dict(
        same=spelling(previous) == spelling(small),
        n=len(ids),
        changed=len(observations),
        padded_same=spelling(previous) == spelling(fixed),
        reversed_same=fixed == back,
    )
    return measure, observations


@torch.inference_mode()
def main(pin):
    t, bound = p.start(
        "packing",
        z.path("service-cuda"),
        z.R / "pack_check.py",
        z.R / "service.py",
        z.R / "grade.py",
        *package.contract(),
        *e.files(),
        gpu=True,
    )
    check = z.read("service-cuda", pin)
    sealed, src, units = grade.open_both(check["seal"])
    trial = list(z.lines(check, "service-cuda.gz"))
    recorded = list(z.lines(sealed, e.RECORD))
    bundle = z.read("package", check["package"])
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = runtime.Reader.load(z.W, pin=bundle["files"][runtime.NAME], device="cuda")
    net = model.camera.fovea
    details = []
    summary = {}
    rows = []
    with e.archive(sealed, e.BANK) as bank:
        for i, (unit, service, old) in enumerate(
            zip(units, trial, recorded, strict=True)
        ):
            assert old["photo"] == service["photo"] == unit["sha"]
            record, h = e.load(bank, i)
            assert h == old["bank"]
            tape = e.restore(record)
            for mode in ("normal", "other_q"):
                key = p.id_of("predict", mode, "grid")
                ids = old["emitted"][key]["sites"]
                tie = service["replies"][mode]
                assert tie["agree"]["boxes"] and tie["agree"]["fingerprint"]
                assert tape.fingerprint(ids) == tie["rgb"]
                m, delta = probe(net, tape, ids, record["readback"], model.labels)
                assert m["same"] == tie["agree"]["spelling"]
                details.extend(dict(mode=mode, **d) for d in delta)
                summary.setdefault(mode, Counter()).update(m)
                rows.append(dict(i=i, mode=mode, **m))
            if (i + 1) % 64 == 0:
                print(i + 1, flush=True)
    print(summary, details[:4], flush=True)
    file = "packing.gz"
    z.publish(
        "packing",
        t,
        bound,
        service=pin,
        summary=summary,
        observations=details,
        files={file: c.rows(z.W / file, rows)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
