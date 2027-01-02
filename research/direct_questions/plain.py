"""Untouched publisher vocabulary and body, with the camera transcript as a control."""

from collections import Counter
import sys
from time import perf_counter

import torch
from equisymbol.direct_questions.forms import INSTRUCTION, VIEWS
from equisymbol.phrase_ink import alphabet as a, restore
from research.written_numbers.emit import batches
from . import study as s, observe, panel, emit, preflight
from .study import c

CODE = [*emit.CODE, s.R / "reopen.py", s.R / "plain.py"]
OUTPUT = "plain.gz"
PAD = 151643
EOS = (151645, 151643)
LIMIT = 128
PINS = {
    "tokenizer.json": a.TOKEN,
    "config.json": a.CONFIG,
    "model.safetensors.index.json": a.INDEX,
    "tokenizer_config.json": "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3",
    "generation_config.json": "835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48",
    **restore.WEIGHTS,
}


def source(camera, requests):
    for r, v in zip(
        s.rows(requests, panel.QUESTIONS), s.rows(camera, observe.OBSERVED), strict=True
    ):
        assert (
            r["key"] == v["key"]
            and r["picture"] == v["picture"]
            and r["typed"] == v["typed"]
        )
        yield r["key"], "typed", r["text"]
        yield r["key"], "picture", v["observed"]


def encode(tok, text):
    content = INSTRUCTION + "\n" + text
    messages = [dict(role="user", content=content)]
    line = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert content in line and line.endswith("<|im_start|>assistant\n")
    ids = tok.encode(line, add_special_tokens=False)
    assert ids.count(a.IM) == 2 and ids.count(a.EOS) == 1
    return ids


def stopped(ids):
    for i, k in enumerate(ids):
        if k in EOS:
            assert all(v == PAD for v in ids[i + 1 :])
            return ids[:i], "eos", k
    if len(ids) != LIMIT:
        raise ValueError("Incomplete text decode")
    return ids, "limit", None


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        a.DIRECTORY, local_files_only=True, trust_remote_code=False
    )


@torch.no_grad()
def main(pin):
    t, b = s.begin("plain", *CODE, c.check(s.path("reopen"), pin), gpu=True)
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
    plan = list(batches({i: len(x) for i, x in prompts.items()}))
    for j, idx in enumerate(plan):
        m = max(len(prompts[i]) for i in idx)

        def pad(x, k):
            return [k] * (m - len(x)) + x

        inp = torch.tensor([pad(prompts[i], PAD) for i in idx], device="cuda")
        mask = torch.tensor([pad([1] * len(prompts[i]), 0) for i in idx], device="cuda")
        out = net.generate(input_ids=inp, attention_mask=mask, generation_config=config)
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
    s.finish(
        "plain",
        t,
        b,
        board=meter,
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
