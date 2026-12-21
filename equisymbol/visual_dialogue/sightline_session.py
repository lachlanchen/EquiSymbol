"""A single causal conversation on the original eight-billion-scale reader.

The transcript is the prompt and the recovered visual feedback addresses.
No recognition of photographed words or reconstruction from display text is
used when the next question arrives.
"""

from dataclasses import dataclass
import torch
from . import foveal, mixed, network, prompt, reading, session, sightline, surface


def compile_request(reader, question, page, view, *, sight=False):
    """Preserve a drawing between ordinary words at its own resolution."""
    if view not in foveal.UNIFORM:
        raise ValueError("Choose a uniform view for a conversation")
    if (
        not sight
        and question.page is None
        and question.lexical(reader.proc.tokenizer) is None
    ):
        pieces = mixed.runs(question)
        if any(isinstance(x, str) and x.strip() for x in pieces) and any(
            isinstance(x, mixed.Glyph) for x in pieces
        ):
            source = (
                None
                if page is None
                else sightline.f.plane(
                    reader.proc, page.picture(), foveal.UNIFORM[view]
                )
            )
            return mixed.arrange(reader.proc, pieces, page=source)
    req, direct = sightline.native(reader.proc, question, page, False, view, sight)
    return mixed.Plan(req, "readback" if direct else "vision")


# One turn uses the measured 3,072-position input. Keep a distinct transcript
# so even a full-resolution sheet can be followed by a pictured question.
# At bfloat16, 36 layers, 8 key/value heads and 128 coordinates each,
# 6,144 cached positions take at most 864 MiB of persistent K and V per tab.
CAPACITY = 2 * prompt.MAX_PREFIX


@dataclass(frozen=True)
class Transcript:
    ids: tuple[int, ...]
    planes: tuple[prompt.Plane, ...]

    def __post_init__(self):
        if not 0 < len(self.ids) <= CAPACITY:
            raise ValueError(
                "The conversation is full. Save the glyphs or start another reading."
            )
        if sum(p.length for p in self.planes) != self.ids.count(prompt.IMAGE_ID):
            raise ValueError("Picture positions disagree with transcript")


def extend(tokenizer, previous, current):
    if previous is None:
        raise ValueError("No complete turn is available to continue")
    line = tuple(tokenizer.encode("\n", add_special_tokens=False))
    prefix = previous.content
    return Transcript(
        prefix.ids + (prompt.END,) + line + current.ids,
        prefix.planes + current.planes,
    )


def saved(target, answer, cache):
    if not answer.complete or len(target.ids) + len(answer.feedback) > CAPACITY:
        return None
    # The last decision is the unconsumed stop. The next user boundary
    # will supply END and the newline, even after the alternate stop.
    visible = Transcript(target.ids + answer.feedback[:-1], target.planes)
    if cache is None or cache.get_seq_length() != len(visible.ids):
        raise ArithmeticError("Inconsistent visual history")
    return session.Past(visible, cache)


@torch.inference_mode()
def compose(net, target, previous, limit, on_mark):
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 512:
        raise ValueError("Choose 1 to 512 decisions")
    step = session.input_step(net.model, target, previous)
    cache = previous.attach(target) if previous is not None else None
    pen = surface.Surface(before_feedback=on_mark)
    for _ in range(limit):
        out = net.model(**step, use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        scores = net.lm_head(out.last_hidden_state[:, -1])
        next_id = pen.step(scores[0].float().cpu().numpy())
        if pen.closed:
            break
        step = network.next_input(
            step["attention_mask"],
            step["position_ids"],
            torch.tensor([[next_id]], device=net.device),
        )
        del out
    answer = pen.finish()
    return answer, saved(target, answer, cache)


@dataclass
class Exchange:
    reply: sightline.Reply
    plan: dict

    def export(self):
        manifest, assets = self.reply.export()
        result = self.reply.turn.result
        manifest.update(
            path=self.plan["route"],
            history_positions=result.reused,
            follow=result.follow,
            query=self.plan,
        )
        return manifest, assets


class Dialogue:
    def __init__(self, reader):
        self.reader = reader
        self.close()

    def close(self):
        self.history = None
        self.page = None

    def ask(
        self,
        *question,
        page=None,
        follow=False,
        sight=False,
        mode="whole",
        limit=192,
        before_feedback=None,
    ):
        r = self.reader
        with r.lock:
            if follow and page is not None:
                raise ValueError("Attach a new page on a new reading")
            q = r.compose(*question)
            source = None if page is None else r.inspect(page)
            plan = compile_request(r, q, source, mode, sight=sight)
            direct = plan.route == "readback"
            previous = self.history if follow else None
            target = (
                extend(r.proc.tokenizer, previous, plan.target)
                if follow
                else plan.target
            )
            call = (
                q.lexical(r.proc.tokenizer)
                if direct
                else session.View(q.picture(), plan.target.planes[-1], q.page, q.glyphs)
            )
            answer, history = compose(r.net, target, previous, limit, before_feedback)
            result = session.Result(
                answer,
                call,
                "sightline",
                len(target.ids),
                previous.n if previous else 0,
                follow,
                False,
            )
            used = self.page if follow else source
            turn = reading.Turn(q, used, direct, result)
            reply = sightline.Reply(
                r.about,
                turn,
                mode if target.planes else "alphabet",
                limit,
                tuple(map(sightline.f.shape, target.planes)),
            )
            self.history = history
            self.page = used
            return Exchange(reply, plan.receipt())
