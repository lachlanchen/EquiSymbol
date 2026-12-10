"""Right-padded multimodal histories with one readout per supervised answer state."""
from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class Example:
    inputs: dict
    target: torch.Tensor
    history: torch.Tensor
    first: int

    @property
    def length(self):
        return self.history.numel()


def example(chat, prompt, image, answer):
    inputs = chat.inputs(prompt, image)
    prompt_ids = inputs["input_ids"][0]
    if prompt_ids.numel() > 1536:
        return None
    tok = chat.processor.tokenizer
    target = torch.tensor((tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id])[:384],
                          device=prompt_ids.device)
    return Example(inputs, target, torch.cat((prompt_ids, target[:-1])), prompt_ids.numel()-1)


def subgroups(rows):
    group = []
    real = 0
    for row in sorted(rows, key=lambda s: s.length):
        padded = row.length * (len(group)+1)
        if group and (padded > 1200 or padded > 2 * (real+row.length)):
            yield group
            group = []
            real = 0
        group.append(row)
        real += row.length
    if group:
        yield group


def backward_group(chat, rows):
    pad = chat.processor.tokenizer.pad_token_id
    ids = torch.nn.utils.rnn.pad_sequence([r.history for r in rows], batch_first=True, padding_value=pad)
    # A real tokenizer pad ID may occur in a prompt; the lengths define the mask.
    lengths = torch.tensor([r.length for r in rows], device=ids.device)
    mask = torch.arange(ids.shape[1], device=ids.device)[None, :] < lengths[:, None]
    inputs = dict(input_ids=ids, attention_mask=mask.long(), use_cache=False)
    for key in ("pixel_values", "image_grid_thw"):
        fields = [r.inputs[key] for r in rows if key in r.inputs]
        if fields:
            inputs[key] = torch.cat(fields, dim=0)
    hidden = chat.model.model(**inputs).last_hidden_state
    selected = torch.cat([hidden[i, r.first:r.first+r.target.numel()] for i,r in enumerate(rows)])
    # Use one batch dimension so the native learned pixel motor sees its normal shape.
    logits = chat.model.lm_head(selected.unsqueeze(0))[0].float()
    ink = chat.model.lm_head.last_ink[0]
    targets = torch.cat([r.target for r in rows])
    token_losses = F.cross_entropy(logits, targets, reduction="none")
    truth = chat.tiles[targets].float()/255
    visible = truth.flatten(1).sum(1) > 0
    pixel_losses = F.binary_cross_entropy_with_logits(ink, truth, reduction="none",
                                                      pos_weight=logits.new_tensor(3.)).mean((1,2))
    sizes = [r.target.numel() for r in rows]
    losses = []
    for words, pixels, active in zip(token_losses.split(sizes), pixel_losses.split(sizes), visible.split(sizes)):
        losses.append(words.mean() + .15*(pixels*active).sum()/active.sum().clamp(min=1))
    total = torch.stack(losses).sum()
    total.backward()
    return float(total.detach())


def backward_batch(chat, records, load_image):
    rows = []
    for record in records:
        item = example(chat, record["prompt"], load_image(record), record["answer"])
        if item is not None:
            rows.append(item)
    value = sum(backward_group(chat, group) for group in subgroups(rows))
    return value, len(rows), sum(r.target.numel() for r in rows)
