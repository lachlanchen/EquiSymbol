"""Architecture reference. Always execute the ordinary unpadded model forward."""

from __future__ import annotations
import torch
from equisymbol.visual_dialogue import network, session, surface
from equisymbol.visual_dialogue import sightline_session as speech
from radial.stream_visible_law import Edge


def change(character):
    cell = surface.partner().joint.alphabet.spelling.cell(character).anonymous()

    def modify(i, prefix, menu):
        if i == 0:
            return Edge(cell=cell) if not len(prefix) else Edge(boundary="word")

    return modify


@torch.inference_mode()
def compose(
    net, target, previous, limit, on_mark=None, *, inspect=None, intervene=None
):
    if inspect is None and intervene is None:
        return speech.compose(net, target, previous, limit, on_mark)
    step = session.input_step(net.model, target, previous)
    cache = previous.attach(target) if previous is not None else None
    pen = surface.Surface(before_feedback=on_mark, intervene=intervene)
    for i in range(limit):
        out = net.model(**step, use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        scores = net.lm_head(out.last_hidden_state[:, -1]).float()
        if inspect is not None:
            inspect(i, scores.clone())
        code = pen.step(scores[0].cpu().numpy())
        if pen.closed:
            break
        step = network.next_input(
            step["attention_mask"],
            step["position_ids"],
            torch.tensor([[code]], device=net.device),
        )
        del out
    answer = pen.finish()
    return answer, speech.saved(target, answer, cache)
