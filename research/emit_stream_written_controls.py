"""Blind reference runs on the transfer reservation. Preserve the 960-cell limit."""

from __future__ import annotations

from base64 import b64encode, b64decode
from collections import Counter
from time import perf_counter
from types import SimpleNamespace
import sys
import torch
from radial import stream_selection_base as baseline, stream_interval_asset as old
from radial import stream_visual_quotation as pages
from radial.stream_codec import START, USER, SOURCE, END, ASSISTANT
from radial.stream_selection_input import CELLS
from radial.stream_edges import Edges
from radial import stream_written_page as ink
from research.stream_legend import sha, write, read
from research import audit_stream_written_sources as sweep, stream_written_cases as plan
from research.stream_written_cases import transfer as study
from research.stream_exam_kit import load_rows, save_rows
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.stream_exam_runtime import Evaluation
from research.train_stream_corpus import energy

PROTOCOL = "16fb87b5c3e6f707a40031d297393b19fd7c243bcd1840f559d2965737120ebe"
ROSTER = "5b6727d4327461ccf24a0b97970cadafdd371bd4d916fbe6f157f82901defb69"
SIGN = study.PUBLIC / "controls.json"
SPECS = ("assistant", "visual", "pages")
CODE = (
    "research/emit_stream_written_controls.py",
    "research/stream_exam_runtime.py",
    "research/stream_exam_kit.py",
    "research/stream_foreign_features.py",
    "research/stream_runtime.py",
    "research/train_stream_corpus.py",
    "radial/stream_interval_asset.py",
    "radial/stream_unlabelled_reader.py",
    "radial/stream_visual_quotation.py",
    "radial/stream_passage_pointer.py",
    "radial/stream_selection_base.py",
    "radial/stream_batch.py",
    "radial/stream_edges.py",
    "radial/stream_selection_input.py",
)


def file(k):
    assert k in SPECS
    return study.PRIVATE / ("control-" + k + ".jsonl.gz")


def bind(pin):
    if (
        not __debug__
        or sha(study.PUBLIC / "comparators.md") != PROTOCOL
        or sha(sweep.DOCUMENT) != ROSTER
        or sha(baseline.CARD) != baseline.PIN
        or sha(pages.CARD / "fit-pages.json") != pin
    ):
        raise ValueError("Authenticate original visual readers")
    return dict(
        protocol=PROTOCOL,
        roster=ROSTER,
        assistant=baseline.PIN,
        visual=old.FIT,
        pages=pin,
        limit=CELLS,
        software={p: sha(p) for p in CODE},
    )


def prompts(sources, study_list, codec):
    for row, info in zip(sources, study_list["cases"], strict=True):
        for side, q in enumerate(row["questions"]):
            text = row["context"]
            intro = plan.catalog.reading(text, q, info["language"])
            plain = [START, USER, *codec.encode(intro), END, ASSISTANT]
            separate = [START, USER, *codec.encode(q), END, SOURCE, *codec.encode(text), END, ASSISTANT]
            for kind, tokens in zip(("cue", "source"), (plain, separate), strict=True):
                yield dict(uid=f'{row["rank"]}/{side}/{kind}', form=kind, tokens=tokens)


def typed(device, requests, manifest):
    codec, _ = baseline.lexicon()
    model, details = baseline.frozen(device)
    engine = Evaluation(SimpleNamespace(net=model, codec=codec, head=None, name="shared"))
    examples = list(prompts(requests, manifest, codec))
    available = [x for x in examples if len(x["tokens"]) + 48 <= 1024]
    answers = engine.free([q["tokens"] for q in available], 48)
    saved = dict(zip((x["uid"] for x in available), answers, strict=True))
    out = [dict(uid=i["uid"], length=len(i["tokens"]), reply=saved.get(i["uid"])) for i in examples]
    return out, dict(
        **details,
        asked=len(examples),
        supported=len(available),
        stops=dict(Counter(x["stop"] for x in answers)),
    )


def page_parts(page):
    # Match the adapter exactly. Only structural positions determine the fields.
    p = page.positions
    n = p.index(ink.SOURCE)
    assert (
        p[0] == ink.START
        and p[1] == ink.USER
        and p[n - 1] == p[-2] == ink.END
        and p[-1] == ink.ASSISTANT
    )
    return study.Folio(p[2 : n - 1]), study.Folio(p[n + 1 : -2])


def readback(doc, observation):
    pos, errors = Edges.receive(b64decode(observation["edges"], validate=True))
    if any(errors):
        raise ValueError("Changed interval code")
    g = pos.subset(doc).strip_labels()
    if (
        pos.left != observation["start"]
        or pos.length != observation["length"]
        or g.fingerprint != observation["picture"]
    ):
        raise ValueError("Pixels differ from selected passage")
    return g


def select(model, group):
    valid = []
    result = []
    for q in group:
        user, doc = page_parts(q.page)
        row = dict(uid=q.uid, n=len(user) + len(doc), output=None)
        if row["n"] <= CELLS:
            valid.append((row, (user, doc)))
        result.append(row)
    if valid:
        decisions = model.predict([item for _, item in valid], raw=True)
        for (row, (_, doc)), result_ in zip(valid, decisions, strict=True):
            data = dict(
                edges=b64encode(result_.edges).decode(),
                start=result_.left,
                length=len(result_.visual),
                picture=result_.visual.fingerprint,
                probability=result_.probability,
                runner_up=result_.runner_up,
            )
            assert readback(doc, data) == result_.visual
            row["output"] = data
    return result


def visual(key, pin, device, registry):
    net = old.load(device=device) if key == "visual" else pages.load(pin, device=device)
    assert net.joint is None
    source = plan.Sources()
    batch = []
    out = []
    for q in sweep.verify("transfer", source.cases("transfer", sweep.TRANSFER), registry):
        batch.append(q)
        if len(batch) == 24:
            out.extend(select(net, batch))
            batch = []
    if batch:
        out.extend(select(net, batch))
    return out, dict(
        parameters=sum(p.numel() for p in net.layer.parameters()),
        sensor=sum(p.numel() for p in net.eye.parameters()),
        asked=len(out),
        supported=sum(t["output"] is not None for t in out),
    )


def authenticated(pin):
    if not __debug__ or not pin or sha(SIGN) != pin:
        raise ValueError("All three controls required")
    x = read(SIGN)
    if bind(x["bindings"]["pages"]) != x["bindings"] or set(x["arms"]) != set(SPECS):
        raise ValueError("Unexpected control release")
    return {k: list(load_rows(file(k), x["arms"][k]["digest"])) for k in SPECS}


def main(pin):
    t = perf_counter()
    if SIGN.exists() or any(file(k).exists() for k in SPECS):
        raise FileExistsError(SIGN)
    tag = bind(pin)
    registry = sweep.load(ROSTER)
    requests, manifest = study.requests(sweep.TRANSFER)
    with job(0.62) as owner:
        if owner.world != 1:
            raise ValueError("One device")
        start = energy(owner.gpus)
        outputs = {}
        data = {}
        for arm in SPECS:
            then = perf_counter()
            if arm == "assistant":
                table, counts = typed(owner.device, requests, manifest)
            else:
                table, counts = visual(arm, pin, owner.device, registry)
            torch.cuda.synchronize()
            # Finish all inference before writing any response files.
            assert (
                len(table)
                == len(set(x["uid"] for x in table))
                == (4 if arm == "assistant" else 12) * len(requests)
            )
            data[arm] = table
            outputs[arm] = dict(**counts, seconds=perf_counter() - then)
            print(arm, outputs[arm], flush=True)
        assert bind(pin) == tag
        for arm in SPECS:
            outputs[arm]["digest"] = save_rows(file(arm), data[arm])
        use = resources(t)
        assert use["wall_seconds"] < 5400 and not use["swap"]
        assert use["cgroup_peak"] <= 16 * 2**30 and use["allocated"] <= 19 * 2**30
        write(SIGN, dict(bindings=tag, arms=outputs, cost=use, board=[start, energy(owner.gpus)]))
        print("Controls", sha(SIGN), use, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
