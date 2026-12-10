"""Read a short English record with the standalone EquiSymbol Micro checkpoint."""
import argparse
from pathlib import Path

import torch

from radial.story_runtime import load
from research.story.data import BOUNDARY


@torch.inference_mode()
def read(model, codec, record, question):
    prompt = record.strip() + "\nQuestion: " + question.strip() + "\nAnswer:"
    prefix = [BOUNDARY, *codec.encode(prompt)]
    if len(prefix) > 248:
        raise ValueError("The record and question must fit in 247 prompt tokens.")
    ids = []
    for _ in range(8):
        token = int(model.next_logp(torch.tensor([prefix + ids]))[0].argmax())
        if token == BOUNDARY:
            return {"answer": codec.decode(ids).strip(), "stop": "eos"}
        ids.append(token)
    return {"answer": codec.decode(ids).strip(), "stop": "limit"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record")
    parser.add_argument("question")
    parser.add_argument("--model", type=Path, default=Path("docs/records/model"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, codec = load(args.model)
    import json
    print(json.dumps(read(model, codec, args.record, args.question), ensure_ascii=False))


if __name__ == "__main__":
    main()
