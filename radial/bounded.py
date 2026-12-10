"""Answer from the full vocabulary with a bounded, trained passage-group correction."""
import argparse
import json

import torch

from radial.constrained import messages
from radial.reading import Passage, Reader


@torch.inference_mode()
def answer(reader, passage, question, arm="bounded"):
    if arm not in ("base", "full", "bounded", "static"):
        raise ValueError("Unknown reading head")
    tokenizer = reader.tokenizer
    prompt = tokenizer.apply_chat_template(messages(passage, question), tokenize=True,
                                           add_generation_prompt=True, enable_thinking=False)
    if len(prompt) > 2048:
        raise ValueError("Prompt exceeds 2048 tokens")
    evidence = Passage(tokenizer.encode(passage, add_special_tokens=False))
    current = torch.tensor([prompt], device=reader.device)
    history = []
    cache = None
    stop = "length"
    for _ in range(24):
        state = reader.net.model(current, past_key_values=cache, use_cache=True)
        cache = state.past_key_values
        hidden = state.last_hidden_state[0, -1]
        logits = reader.net.lm_head(hidden).float()
        if arm != "base":
            mode = "fixed" if arm == "static" else "radial"
            groups = reader.fixed if mode == "fixed" else evidence.groups(
                history, reader.size, reader.stops, reader.device)
            shift = reader.adapters[mode](hidden.float())
            if arm != "full":
                shift = shift / 16
            logits = logits + shift[groups]
        token = int(logits.argmax())
        if token in reader.stops:
            stop = "eos"
            break
        history.append(token)
        current = torch.tensor([[token]], device=reader.device)
    return dict(text=tokenizer.decode(history), tokens=history, stop=stop)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passage", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--arm", choices=("bounded", "static", "full", "base"), default="bounded")
    args = parser.parse_args()
    torch.set_num_threads(2)
    reader = Reader(device=args.device)
    reader.restore(modes=("fixed",) if args.arm == "static" else ("radial",))
    print(json.dumps(answer(reader, args.passage, args.question, args.arm), ensure_ascii=False))
