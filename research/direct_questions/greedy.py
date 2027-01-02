"""The registered greedy text control. Retain the unscored defaults run separately."""

from collections import Counter
import sys
from time import perf_counter
import torch
from equisymbol.direct_questions.forms import VIEWS
from equisymbol.phrase_ink import alphabet as a
from research.written_numbers.emit import batches
from . import study as s, preflight, plain
from .plain import source, encode, stopped, tokenizer, PINS, EOS, PAD, LIMIT
from .study import c

CODE = [*plain.CODE, s.R / "greedy.py", s.A / "decoding.md"]
OUTPUT = "greedy.gz"


class Argmax:
    """Tap the final logits without changing any value or the random state."""

    def __init__(self):
        self.chosen = []

    def __call__(self, input_ids, scores):
        self.chosen.append(scores.argmax(-1))
        return scores

    def check(self, ids):
        maxima = torch.stack(self.chosen, 1)
        if maxima.shape != ids.shape:
            raise ValueError("Missing generation decisions")
        ended = (ids == EOS[0]) | (ids == EOS[1])
        active = (ended.long().cumsum(1) - ended.long()) == 0
        if not torch.equal(maxima[active], ids[active]):
            raise ValueError("A non-greedy token was returned")
        if not bool((ids[~active] == PAD).all()):
            raise ValueError("Unexpected post-stop value")
        return int(active.sum())


@torch.no_grad()
def main(previous):
    t, b = s.begin("greedy", *CODE, c.check(s.path("plain"), previous), gpu=True)
    defaults = s.read("plain", previous)
    s.file(defaults, plain.OUTPUT)
    pin = defaults["reopen"]
    doc = s.read("reopen", pin)
    camera = s.read("observe", doc["observe"])
    requests = s.read("panel", doc["panel"])
    for name, digest in PINS.items():
        c.check(a.DIRECTORY / name, digest)
    from transformers import Qwen3ForCausalLM, GenerationConfig

    meter = preflight.earlier.s.earlier.energy.energy()
    started = perf_counter()
    tok = tokenizer()
    net = (
        Qwen3ForCausalLM.from_pretrained(
            a.DIRECTORY,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    assert (
        tuple(net.generation_config.eos_token_id) == EOS
        and net.generation_config.pad_token_id == PAD
    )
    config = GenerationConfig(
        do_sample=False,
        eos_token_id=list(EOS),
        pad_token_id=PAD,
        bos_token_id=PAD,
        max_new_tokens=LIMIT,
        use_cache=True,
    )
    torch.cuda.synchronize()
    loaded = perf_counter()
    fields = list(source(camera, requests))
    prompts = {i: encode(tok, v) for i, (_, _, v) in enumerate(fields) if v}
    records = []
    for i, (key, view, value) in enumerate(fields):
        records.append(
            dict(
                key=key,
                view=view,
                input=c.digest(value) if value else None,
                answer=None,
            )
        )
    counts = {view: Counter() for view in VIEWS}
    decisions = 0
    plan = list(batches({i: len(x) for i, x in prompts.items()}))
    for j, idx in enumerate(plan):
        m = max(len(prompts[i]) for i in idx)

        def pad(x, k):
            return [k] * (m - len(x)) + x

        inp = torch.tensor([pad(prompts[i], PAD) for i in idx], device="cuda")
        mask = torch.tensor([pad([1] * len(prompts[i]), 0) for i in idx], device="cuda")
        audit = Argmax()
        out = net.generate(
            input_ids=inp,
            attention_mask=mask,
            generation_config=config,
            use_model_defaults=False,
            do_sample=False,
            num_beams=1,
            logits_processor=[audit],
        )
        decisions += audit.check(out[:, m:])
        assert torch.equal(out[:, :m], inp)
        for i, v in zip(idx, out[:, m:].tolist(), strict=True):
            ids, end, eos = stopped(v)
            assert records[i]["answer"] is None
            records[i]["answer"] = dict(
                prompt=prompts[i],
                ids=ids,
                stop=end,
                end=eos,
                text=tok.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                ),
            )
            ctr = counts[records[i]["view"]]
            ctr.update(issued=1, tokens=len(ids), prompt=len(prompts[i]))
            ctr[end] += 1
        if not (j + 1) % 16:
            print("text", j + 1, len(plan), counts, flush=True)
    torch.cuda.synchronize()
    elapsed = perf_counter() - loaded
    assert len(fields) == len(VIEWS) * s.COUNT
    files = {OUTPUT: c.rows(s.W / OUTPUT, records)}
    assert decisions == sum(v["tokens"] + v["eos"] for v in counts.values())
    assert defaults["issued"] == len(prompts) and defaults["panel"] == doc["panel"]
    s.finish(
        "greedy",
        t,
        b,
        board=meter,
        defaults_unscored=previous,
        argmax_verified=decisions,
        reopen=pin,
        emit=doc["emit"],
        observe=doc["observe"],
        panel=doc["panel"],
        writer=PINS,
        weights=sum(p.numel() for p in net.parameters()),
        load=loaded - started,
        files=files,
        seconds=elapsed,
        counts=counts,
        requested=len(records),
        issued=len(prompts),
        groups=len(plan),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
