"""Record probabilities from the scores actually used by greedy generation."""
from contextlib import contextmanager

import torch


@torch.no_grad()
def decision(logits, slots):
    scores=logits[0,-1].detach().float()
    if scores.numel()%slots:
        raise ValueError("Incomplete symbol group")
    token=int(scores.argmax())
    group,slot=divmod(token,slots)
    group_logits=scores[group*slots:(group+1)*slots]
    total=scores.logsumexp(0)
    local=group_logits.logsumexp(0)
    value=scores[token]
    return dict(token_id=token,group=group,slot=slot,
                token_probability=float((value-total).exp()),
                group_probability=float((local-total).exp()),
                slot_given_group=float((value-local).exp()))


@contextmanager
def record_decisions(head,enabled,slots=64):
    rows=[]
    handle=None
    if enabled:
        def record(module,inputs,output):
            rows.append(decision(output,slots))
        handle=head.register_forward_hook(record)
    try:
        yield rows
    finally:
        if handle is not None:
            handle.remove()


def align(rows,ids):
    if [r["token_id"] for r in rows] != ids:
        return {"status":"unavailable","reason":"Generation altered the raw greedy decisions."}
    return {"status":"verified","rows":rows}
