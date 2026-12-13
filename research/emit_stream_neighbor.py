"""Free continuous page and secondary table replies to a sealed roster of visual prompts."""

from __future__ import annotations
from collections import defaultdict
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

from radial.stream_codec import END, V
from radial.stream_local_words import Bound
from radial.stream_neighbor import pack, ACTIONS
from radial.stream_mix_decode import Decoder
from radial.stream_match_router import prompt as mixed_prompt
from radial.stream_visual_match import prompt as legacy_prompt, OLD, NEW
from research import register_stream_neighbor as panel
from research import train_stream_neighbor as train
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha
from research.stream_writing_draws import gpu, resources

OUTPUT = panel.PRIVATE / "emissions.jsonl.gz"
FREEZE = panel.PUB / "freeze.json"
ARMS = dict(page=train.ARMS, table=("original", "brush", "equal", "router"))
BOUND = (
    "research/emit_stream_neighbor.py",
    "research/register_stream_neighbor.py",
    "research/stream_neighbor_questions.py",
    "research/emit_stream_interleaved.py",
    "radial/stream_neighbor.py",
    "radial/stream_match_router.py",
    "radial/stream_mix_decode.py",
    "radial/stream_visual_match.py",
    "radial/stream_interleaved.py",
)


def identify(pin):
    if not __debug__ or not pin or sha(panel.SEAL) != pin:
        raise ValueError("Missing independent enrollment")
    r = read(panel.SEAL)
    if not r["eligible"]:
        raise ValueError("Ineligible panel")
    cfg = r["bindings"]
    assert cfg["code"] == sha(panel.__file__) and cfg["plan"] == train.corpus.PLAN
    assert all(
        sha(f) == r["private"][f.name]
        for f in (panel.INDEX, panel.BANK, panel.QUESTIONS, panel.KEY, panel.TABLES, panel.PAGES)
    )
    assert sha(panel.verification.VERIFY) == cfg["detector"]
    assert train.attest("continue", cfg["control"])["router"] == cfg["router"]
    assert train.attest("displace", cfg["candidate"])["router"] == cfg["router"]
    return r, dict(seal=pin, code={f: sha(f) for f in BOUND})


def observations(seal):
    raw = load_rows(panel.QUESTIONS, seal["private"][panel.QUESTIONS.name])
    data = []
    for i, r in enumerate(raw):
        assert set(r) == {"id", "mode", "observation"} and r["mode"] in ARMS and i == r["id"]
        obs = r["observation"]
        event = None
        if obs is not None:
            assert set(obs) == {"prompt", "bank"}
            event = Bound(tuple(obs["prompt"]), (), tuple(obs["bank"]))
            assert len(event.positions) >= 2 and max(event.objects) < seal["photos"]
            assert event.length + ACTIONS - 1 <= 1024
        data.append((r["mode"], event))
    assert len(data) == seal["queries"]
    return data


def chunks(ids, requests):
    order = sorted(ids, key=lambda i: len(requests[i][1].prompt))
    k = 0
    while k < len(order):
        b = min(len(order), k + 64)
        while (b - k) * (len(requests[order[b - 1]][1].prompt) + ACTIONS) > 8192:
            b -= 1
        assert b > k
        yield order[k:b]
        k = b


def frozen(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Need every answer")
    r = read(FREEZE)
    d, b = identify(r["bindings"]["seal"])
    assert b == r["bindings"]
    items = observations(d)
    replies = list(load_rows(OUTPUT, r["data"]))
    assert len(replies) == len(items)
    for i, ((mode, event), reply) in enumerate(zip(items, replies, strict=True)):
        assert i == reply["id"] and mode == reply["mode"]
        if event is None:
            assert not reply["answers"] and reply["matches"] is None
            continue
        assert tuple(reply["answers"]) == ARMS[mode] and (mode == "page") == bool(reply["matches"])
        for y in reply["answers"].values():
            acts = y["actions"]
            assert 1 <= len(acts) <= ACTIONS and len(acts) == len(y["logps"])
            assert (y["stop"] == "eos") == (acts[-1] == END)
            assert acts[-1] == END or len(acts) == ACTIONS
            assert END not in acts[:-1] and all(
                0 <= k <= END or V <= k < V + len(event.objects) for k in acts
            )
            assert all(np.isfinite(y["logps"]))
    return r, d, items, replies


def neighbors(batch):
    """Only supply the position of the query to the privileged cosine controls."""
    occ = batch.occurrences
    last = occ.present.sum(-1) - 1
    live = torch.arange(occ.index.size(1), device=occ.index.device)[None, :] < last[:, None]
    results = []
    # Compute on CPU in FP64, first maximum in prompt order.
    for visual in [occ.features, occ.coordinates[:, :, :NEW]]:
        x = visual.gather(1, occ.objects[:, :, None].expand(-1, -1, visual.size(2))).cpu().double()
        x = F.normalize(x, dim=-1)
        u = x[torch.arange(len(x)), last.cpu()]
        mass = (x * u[:, None, :]).sum(-1).masked_fill(~live.cpu(), -torch.inf)
        results.append(mass.argmax(1).tolist())
    return [dict(original=a, brush=b) for a, b in zip(*results, strict=True)]


@torch.inference_mode()
def respond(name, method, model, adapter, requests, views, router, answers):
    ids = [i for i, (k, v) in enumerate(requests) if k == name and v is not None]
    if not ids:
        return dict(executed=0)
    check = train.origin.FieldComparison(adapter)
    writer = Decoder(model, check)
    listen = train.origin.Feedback()
    start = time.perf_counter()
    changed = 0
    worst = 0.0
    for t, group in enumerate(chunks(ids, requests), 1):
        rows = [requests[i][1] for i in group]
        if name == "page":
            prompt = pack(rows, views, router)
            if method == "frozen":
                for i, record in zip(group, neighbors(prompt), strict=True):
                    answers[i]["matches"] = record
        elif method in ("original", "brush"):
            prompt = legacy_prompt(
                rows,
                views.device,
                views[:, :OLD],
                method,
                comparison=views[:, OLD:] if method == "brush" else None,
            )
        else:
            prompt = mixed_prompt(
                rows,
                views.device,
                views[:, :OLD],
                views[:, OLD:],
                router if method == "router" else None,
            )
        prob = []

        def observer(step, keys, scores, pick, logp):
            assert scores.field is not None and step == len(prob)
            prob.append(logp)

        actions = writer.generate(prompt, ACTIONS, wire=listen, observe=observer)
        logged = torch.stack(prob, dim=-1).tolist()
        stats = check.pop(actions)
        for i, out, diagnostic, lp in zip(group, actions, stats, logged, strict=True):
            changed += diagnostic["mode_changes"]
            worst = max(worst, diagnostic["slot_error"])
            answers[i]["answers"][method] = dict(
                actions=list(out),
                stop="eos" if out[-1] == END else "cap",
                field=diagnostic,
                logps=lp[: len(out)],
            )
        if t % 100 == 0:
            print(name, method, t, round(time.perf_counter() - start, 1), flush=True)
    assert listen.count == sum(len(answers[i]["answers"][method]["actions"]) for i in ids)
    return dict(
        executed=len(ids),
        batches=t,
        decisions=listen.count,
        changed=changed,
        worst=worst,
        seconds=time.perf_counter() - start,
    )


def main(pin):
    start = time.perf_counter()
    assert not OUTPUT.exists() and not FREEZE.exists()
    train.origin.cv2.setNumThreads(1)
    with gpu() as (owner, cg):
        train.configure()
        spec, bindings = identify(pin)
        requests = observations(spec)
        cfg = spec["bindings"]
        system, old, a, b, router = train.fixed(cfg["router"], owner.device)
        net = system.net
        arms = {
            k: train.restored(k, cfg[n], net, old)
            for k, n in zip(train.ARMS, ("reader", "control", "candidate"), strict=True)
        }
        with panel.pictures() as get:
            fields = np.stack([train.corpus.planes(get(i)) for i in range(spec["photos"])])
        views = train.route.before.bank(a, b, torch.from_numpy(fields), owner.device).clone()
        assert torch.isfinite(views).all()
        answers = [dict(id=i, mode=m, answers={}, matches=None) for i, (m, _) in enumerate(requests)]
        timings = defaultdict(dict)
        print(
            "views", tuple(views.shape), len(answers), round(time.perf_counter() - start, 1), flush=True
        )
        for cohort, branches in ARMS.items():
            for name in branches:
                reader = arms[name] if cohort == "page" else old
                costs = respond(cohort, name, net, reader, requests, views, router, answers)
                timings[cohort][name] = costs
                print(cohort, name, costs, flush=True)
        assert identify(pin)[1] == bindings and time.perf_counter() - start < 7200
        write(
            FREEZE,
            dict(
                bindings=bindings,
                timings=timings,
                data=save_rows(OUTPUT, answers),
                cost=resources(owner, cg, start),
            ),
        )
        frozen(sha(FREEZE))
        print(sha(FREEZE), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
