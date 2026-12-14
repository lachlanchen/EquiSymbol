"""Hold the live CPU selector and pictures fixed while replacing the recorded evidence."""

from __future__ import annotations
from zipfile import ZipFile
from time import perf_counter
import sys
import numpy as np
import torch

from radial.stream_passage_pointer import Reader, INTERVAL
from research import check_stream_quote_desk as live
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt
from research.grade_stream_editions import audit

SCRIPT = "research/check_stream_quote_precision.py"
WEB = live.HERE / "native-browser.json"
OUT = live.HERE / "native-replay.json"


def summarize(scores, reference):
    valid = np.isfinite(reference)
    assert np.array_equal(valid, np.isfinite(scores))
    ranking = np.argsort(-scores, kind="stable")[:2]
    first, offset = divmod(int(ranking[0]), INTERVAL)
    return dict(
        left=first,
        right=first + offset + 1,
        margin=float(scores[ranking[0]] - scores[ranking[1]]),
        max_absolute=float(abs(reference[valid] - scores[valid]).max()),
    )


@torch.inference_mode()
def replay(arm, meta, stored, checks, images):
    model = Reader.load(arm, meta["models"][arm], device="cpu")
    rows = []
    for sample in checks:
        idx = sample["index"]
        i = next(j for j, r in enumerate(stored) if r["initial"] == idx and r["edition"] == "matched")
        row = stored[i]
        q, d = live.prior.fetch(images, model.joint, row)
        n = len(q) + len(d)
        offset = sum(len(v["words"][1]) for v in stored[:i])
        with (live.prior.ROOT / (arm + ".logits")).open("rb") as f:
            f.seek(4 * INTERVAL * offset)
            gold = audit.checked(f, len(d) * 4 * INTERVAL, row["scores"][arm])
        source = np.frombuffer(gold, "<f4")
        state = model.observe([(q, d)])
        start = len(q) * INTERVAL

        def score(page):
            v = model.layer(page, state.bank).float()[0, start:].cpu().numpy()
            return summarize(v, source)

        single = score(state.page)
        baseline = summarize(source, source)
        assert [baseline["left"], baseline["right"]] == sample["stored"]
        original = sample["trials"]["binary"]
        assert single["left"] == original["first"] and single["right"] == original["last"]
        evidence = None
        if arm == "native":
            cut = sum(v["cells"] for v in stored[:i])
            with (live.prior.ROOT / "native.u8").open("rb") as f:
                f.seek(160 * cut)
                blob = audit.checked(f, 160 * n, row["observations"][arm]["attention"])
            attn = torch.from_numpy(np.frombuffer(blob, "u1").copy().reshape(1, n, 160))
            differences = (attn.int() - state.page.attention.int()).abs()
            delta = score(state.page._replace(attention=attn))
            evidence = dict(
                changed=int((differences > 0).sum()),
                elements=differences.numel(),
                maximum=int(differences.max()),
                injected=delta,
                regained=all(delta[k] == baseline[k] for k in ("left", "right")),
            )
        rows.append(
            dict(
                arm=arm,
                index=idx,
                same_reading=list(state.reading[0]) == row["words"],
                same_layout=live.h(state.page.layout.numpy().tobytes()) == row["layout"],
                stored=baseline,
                cpu=single,
                evidence=evidence,
            )
        )
    return rows


def main(pin):
    start = perf_counter()
    root = cpu()
    assert __debug__ and not OUT.exists() and pin == sha(WEB)
    web = read(WEB)
    assert web["prior"] == live.RESULT and read(live.grades.OUT)["freeze"] == live.FROZEN
    meta, stored = live.prior.closed(live.FROZEN)
    records = []
    with ZipFile(live.prior.source.LOCAL / "pages.zip") as pages:
        for arm in ("image", "native"):
            selection = [r for r in web["cases"] if r["arm"] == arm]
            records.extend(replay(arm, meta, stored, selection, pages))
    assert len(records) == len(web["cases"]) == 8
    item = dict(
        script=sha(SCRIPT), web=pin, freeze=live.FROZEN, cases=records, cost=receipt(root, start)
    )
    write(OUT, item)
    print("terminal", sha(OUT), item["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
