"""Compare the truncated training-only teacher with the original on two public fixtures."""

from time import perf_counter
import sys

import torch
from tokenizers import Tokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model

from research import ilm_mentor_targets as m
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt

OUT = m.pages.PUBLIC / "reference.json"


@torch.inference_mode()
def main(pin):
    start = perf_counter()
    cg = cpu()
    if OUT.exists() or not __debug__ or sha(m.pages.REPORT) != pin:
        raise FileExistsError(OUT)
    d = m.pages.verify(pin)
    tok = Tokenizer.from_file(str(m.pages.CHECKPOINT / "tokenizer.json"))
    rows = []
    pairs = (
        ("詩人在哪裡寫詩？", "初夏，詩人在渡口寫下三行詩。"),
        ("Who made tea?", "It was Mira who made tea."),
    )
    for i, (q, p) in enumerate(pairs):
        enc = m.pages.encode(tok, p)
        rows.append([i, len(q), len(p), m.pages.encode(tok, q).ids, enc.ids, enc.offsets])
    data, link, offset = m.batch(rows, d["separator"], d["blank"])
    ref = Qwen3Model.from_pretrained(
        m.pages.CHECKPOINT, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    size = sum(v.numel() for v in ref.parameters())
    ori = ref(data, use_cache=False, output_hidden_states=True, return_dict=True)
    assert len(ori.hidden_states) == 29
    target = ori.hidden_states[14].clone()
    frequencies = ref.rotary_emb.inv_freq.clone()
    del ori, ref
    short = m.teacher("cpu")
    states = short(data, use_cache=False, return_dict=True).last_hidden_state
    print(
        "frequencies",
        frequencies.dtype,
        short.rotary_emb.inv_freq.dtype,
        float((frequencies - short.rotary_emb.inv_freq).abs().max()),
        "state",
        float((target - states).abs().max()),
    )
    assert torch.equal(frequencies, short.rotary_emb.inv_freq)
    assert torch.equal(target, states)
    short.to(dtype=torch.bfloat16)
    quant = short(data, use_cache=False, return_dict=True).last_hidden_state
    drift = float((target - quant).abs().max())
    print("Whole cast", drift)
    f, e = states.chunk(2)
    x = m.transfer(f, e, link, offset, m.projection())
    checks = {}
    m.audit(rows, link, offset, states, x, m.projection(), checks)
    assert (
        len(checks) == 2
        and torch.isfinite(x).all()
        and all(xi[: len(p)].norm() > 0 for xi, (_, p) in zip(x, pairs, strict=True))
    )
    for j, start_token in enumerate(offset):
        assert torch.equal(data[j, start_token - 1 :], data[j + len(rows), start_token - 1 :])
    result = dict(
        bindings=m.pins(),
        replay=sha("research/check_ilm_teacher.py"),
        inputs=pin,
        requests=pairs,
        base=size,
        rotary_cast_max_abs=drift,
        partial=sum(v.numel() for v in short.parameters()),
        states=list(states.shape),
        max_abs=float((target - states).abs().max()),
        checks=checks,
        cost=receipt(cg, start),
    )
    assert not result["cost"]["swap_bytes"]
    write(OUT, result)
    print(sha(OUT), size, result["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
