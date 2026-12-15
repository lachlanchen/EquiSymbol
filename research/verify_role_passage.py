"""Re-evaluate the intervention, using torch and a length-major enumeration."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import sys
import torch
import numpy as np

from radial.stream_folio import Folio
from radial.ilm import ink
from research import emit_role_passage as a
from research.ilm_biography_data import check, read, write, sha

VERIFIED = a.PUBLIC / "verified.json"


def independent(eye, models, scale, p, q, hidden):
    lengths = torch.arange(1, 97).view(96, 1)
    first = torch.arange(len(p)).view(1, -1)
    legal = first + lengths <= len(p)
    w, i = torch.where(legal)
    j = i + w + 1
    addr = (i * 96 + w).numpy()
    order = np.argsort(addr)
    if hidden:
        return np.zeros((6, 64), np.float32), addr[order], np.zeros((len(i), 6), np.float64)
    source = torch.from_numpy(ink.shapes(p.cells)[:, :256])
    usable = source.sum(1) != 0
    h = eye(source.float() / 255)[0].double()
    h[~usable] = 0.0
    h = torch.cat((torch.zeros_like(h[:1]), h.cumsum(0)))
    cnt = torch.cat((torch.zeros(1, dtype=torch.int64), usable.long().cumsum(0)))
    matrix = torch.from_numpy(ink.shapes(q.cells)[:, :256])
    local = eye(matrix.float() / 255)[0].unsqueeze(0)
    pred = torch.cat([m.compass(local, torch.tensor([len(q)])) for m in models])
    mu = h[-1] / cnt[-1].clamp_min(1)
    d = (h[j] - h[i]) / (cnt[j] - cnt[i]).clamp_min(1)[:, None]
    white = torch.nn.functional.linear(d - mu, torch.from_numpy(scale).T)
    unit = torch.nn.functional.normalize(white, dim=-1, eps=1e-12)
    inc = 4.0 * torch.einsum("ia,ka->ik", unit, pred.double())
    return pred.numpy(), addr[order], inc.numpy()[order]


def verify(entries, delta, addr, z, p, previous, store, pages, counts, err):
    for k, key in enumerate(("original", *a.NAMES)):
        z0 = z.ravel()[addr].astype(np.float64)
        if k:
            z0 += delta[:, k - 1]
        out = entries[key]
        winner = int(z0.argmax())
        start, width = divmod(int(addr[winner]), 96)
        end = start + width + 1
        check(
            (start, end, winner, "edge") == tuple(out[m] for m in ("left", "right", "index", "stop")),
            "winning address",
        )
        if not k:
            check(
                start == previous["left"]
                and end == previous["right"]
                and out["sha256"] == previous["sha256"],
                "original ink",
            )
        top = torch.from_numpy(z0).softmax(0).topk(min(2, len(z0))).values
        logz = float(torch.logsumexp(torch.from_numpy(z0), 0))
        for name, value in (
            ("peak", z0[winner]),
            ("probability", top[0]),
            ("normalizer", logz),
            ("runner_up", top[1] if len(top) == 2 else None),
        ):
            if value is None:
                check(out[name] is None, "singleton")
            else:
                err[name] = max(err[name], float(abs(out[name] - float(value))))
        name = out["png"] + ".png"
        if name not in pages:
            raw = store.read(name)
            check(a.stamp(raw) == out["png"], "picture")
            decoded = Folio.read(raw)
            check(decoded == decoded.strip_labels(), "no auxiliary channel")
            pages[name] = decoded.fingerprint
        check(pages[name] == out["sha256"] == p.take(range(start, end)).fingerprint, "physical readback")
        counts[key] += 1


@torch.inference_mode()
def main(pin):
    now = a.optics.begin()
    torch.set_num_threads(1)
    check(not VERIFIED.exists(), "new release")
    freeze, _, rows = a.replay(pin)
    eye, models, scale = a.load(freeze["config"])
    err = Counter()
    counts = Counter()
    pages = {}
    with ZipFile(a.PAGES) as store:
        for r, s, q, p, z, prev, e in a.scored(rows):
            pred, index, inc = independent(eye, models, scale, p, q, s["view"] == "erased")
            check(a.stamp(pred.astype("<f4").tobytes()) == r["directions"], "same predictions")
            check(np.array_equal(index, np.flatnonzero(np.isfinite(z))), "support")
            err["adjustment"] = max(float(np.abs(inc - e).max()), err["adjustment"])
            check(err["adjustment"] < 1e-8, "contrast drift")
            counts["legal"] += len(index)
            verify(r["answers"], inc, index, z, p, prev, store, pages, counts, err)
            if counts["original"] % 500 == 0:
                print("verified", counts["original"], err, flush=True)
        check(
            set(pages) == set(store.namelist())
            and len(store.namelist()) == len(pages) == freeze["counts"]["images"],
            "all images",
        )
    check(
        all(counts[k] == 6752 for k in ("original", *a.NAMES))
        and counts["legal"] == freeze["counts"]["legal"],
        "all answers",
    )
    check(max(err.values()) < 1e-8, "numeric integrity")
    out = dict(
        freeze=pin,
        code=sha(Path(__file__)),
        counts=counts,
        drift=err,
        pages=len(pages),
        cost=a.optics.cost(now, 10800),
    )
    write(VERIFIED, out)
    print(sha(VERIFIED), counts, err)


def complete(pin, digest):
    r = read(VERIFIED)
    check(
        sha(VERIFIED) == digest and r["freeze"] == pin and r["code"] == sha(__file__),
        "independent audit",
    )
    return r


if __name__ == "__main__":
    main(sys.argv[1])
